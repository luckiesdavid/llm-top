#!/usr/bin/env python3
"""Ollama backend for llm-top: token rates from llama-server logs.

Reads `journalctl -fu ollama` since the current PGX boot and shows per model and
slot (parallel request):
  - Prefill (prompt processing) with progress and tokens/s
  - Generation: current tokens/s (last 3 seconds) and average
  - Sum of all slots = total machine throughput
Below that, recent completed requests are shown with the cost those tokens would
have at a cloud API provider (prices in PRICES), plus today's API costs.
Long-term statistics are a known subtotal, not a complete historical PGX value.
The header also shows RAM usage, network usage (Rx/Tx rate of the default-route
interface), and GPU data.

Usage: python3 llm-top.py --backend ollama      (Ctrl+C quits)
"""
import glob
import json
import os
import queue
import threading
import re
import subprocess
import sys
import time
import urllib.request
from collections import deque

import llm_top_common as common
import llm_top_usage as usage_pricing

STALE_S = 8  # after this long without a new log line, the slot is idle

# Prices and formatting are maintained centrally in the common module.
PRICES = common.PRICES
base_name = common.base_name
short = common.short
price_of = common.price_of
gpu = common.gpu
ram = common.ram
net = common.net
rate_fmt = common.rate_fmt
eur = common.eur
bar = common.bar
BOLD = common.BOLD
GRN = common.GRN
YEL = common.YEL
CYN = common.CYN
RED = common.RED
RST = common.RST

RE_LINE = re.compile(r"^(\d+\.\d+)\s+\S+\s+[^:]+:\s?(.*)$")  # journalctl -o short-unix
RE_ID = re.compile(r"id\s+(\d+)\s*\|\s*task\s+(-?\d+)")
RE_GEN = re.compile(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+)\s*t/s,\s*tg_3s\s*=\s*([\d.]+)")
RE_PP = re.compile(r"prompt processing, n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+).*?/\s*([\d.]+) tokens per second")
RE_NEW = re.compile(r"new prompt, n_ctx_slot\s*=\s*(\d+).*task\.n_tokens\s*=\s*(\d+)")
RE_PEVAL = re.compile(r"prompt eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens.*?([\d.]+) tokens per second")
RE_EVAL = re.compile(r"^\s*eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens.*?([\d.]+) tokens per second")
RE_DRAFT = re.compile(r"draft acceptance\s*=\s*([\d.]+)")
RE_INIT = re.compile(r"init sampler")  # prompt loaded -> generation starts
RE_STOP = re.compile(r"stop processing: n_tokens\s*=\s*(\d+)")
RE_SLOTLINE = (RE_NEW, RE_INIT, RE_PP, RE_GEN, RE_PEVAL, RE_EVAL, RE_DRAFT, RE_STOP)

def blank_usage():
    """Return empty counters for a request or time-period summary."""
    return common.empty_usage()


slots = {}            # (model, slot-id) -> dict
done = deque(maxlen=8)
pending = {}          # (slot-id, task) -> dict with completion values
request_serial = {}   # (slot-id, task) -> sequential request lifecycle ID
seen_completions = set()  # (slot, task, lifecycle, time, tokens)
completed_at = {}     # (slot-id, task) -> timestamp of the last stop
# Use a bounded overlap cache so duplicate runner/progress lines cannot
# change the parser state again.
seen_lines = set()
seen_line_order = deque()
LINE_CACHE_SIZE = 4096
today = dict(blank_usage(), date=time.strftime("%Y-%m-%d"))
START = time.time()
history = {
    "total": blank_usage(), "models": {}, "days": {},
    "boot": common.boot_time(), "first": None, "last": None,
    "journal_first": None, "journal_last": None, "journal_cursor": None,
    "day_gaps": {}, "errors": 0,
}


def _usage(value):
    """Copy saved counters without recalculating any EUR values."""
    result = blank_usage()
    if isinstance(value, dict):
        for key in common.USAGE_KEYS:
            try:
                result[key] = float(value.get(key, result[key]))
            except (TypeError, ValueError):
                pass
    return result


def _new_history():
    return {
        "version": 2,
        "boot": common.boot_time(),
        "total": blank_usage(), "models": {}, "days": {}, "day_gaps": {},
        "first": None, "last": None,
        "journal_first": None, "journal_last": None, "journal_cursor": None,
        "errors": 0,
    }


def _normalize_history(state, boot=None):
    """Preserve durable buckets and invalidate only unsafe journal positions.

    A boot change invalidates counter/journal baselines, not the EUR history.
    In particular, no old request is passed through ``request_usage`` again.
    """
    result = _new_history()
    if not isinstance(state, dict):
        state = {}
    result["boot"] = state.get("boot", result["boot"])
    result["total"] = _usage(state.get("total"))
    for key in ("models", "days"):
        values = state.get(key)
        if isinstance(values, dict):
            result[key] = {
                str(name): _usage(usage) for name, usage in values.items()
            }
    gaps = state.get("day_gaps")
    if isinstance(gaps, dict):
        result["day_gaps"] = {
            str(date): int(value) for date, value in gaps.items()
            if isinstance(value, (int, float)) and value > 0
        }
    for key in ("first", "last", "journal_first", "journal_last"):
        value = state.get(key)
        result[key] = value if isinstance(value, (int, float)) else None
    cursor = state.get("journal_cursor")
    result["journal_cursor"] = cursor if isinstance(cursor, str) and cursor else None
    try:
        result["errors"] = max(0, int(state.get("errors", 0)))
    except (TypeError, ValueError):
        pass
    changed = boot is not None and result.get("boot") != boot
    if changed:
        # A cursor or timestamp from an earlier boot cannot safely delimit new
        # requests. Keep every persisted bucket, but do not subtract/replay it.
        result["boot"] = boot
        result["journal_cursor"] = None
        result["journal_last"] = None
        date = time.strftime("%Y-%m-%d")
        result["day_gaps"][date] = result["day_gaps"].get(date, 0) + 1
    return result


def _mark_history_gap(date=None):
    date = date or time.strftime("%Y-%m-%d")
    history["day_gaps"][date] = history["day_gaps"].get(date, 0) + 1


# --- Which log line belongs to which model? ------------------------------------------------------
# All llama-server runners write to the same log without model names.
#  live:      Each runner has an HTTP /slots interface showing which task number
#             is running on which slot -> (slot-id, task) -> model. Exact.
#  history:   For requests from before startup, follow runner starts in the log
#             ("starting llama-server" with model file, context, and slot count).
#             A new request is assigned to a matching runner (same context size
#             per slot, sequential task numbers). This is a heuristic, but it is
#             unambiguous when only one model is loaded.
MANIFESTS = "/usr/share/ollama/.ollama/models/manifests"
runners = []          # running runners: [{"name", "port", "np"}]
log_runners = []      # reconstructed from the log: [{"name", "nctx", "last_task"}]
task_model = {}       # (slot-id, task) -> model name (from /slots)
guess_model = {}      # (slot-id, task) -> model name (reconstructed from log)
assigned = {}         # (slot-id, task) -> model name, fixed at request start
_blob_names = {}      # model file sha256 digest -> "name:tag"
_learned = {}         # same, learned from the log (retained when _blob_names reloads)
_last_poll = 0.0
_history_offline = False


def api(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:11434" + path, data=json.dumps(body).encode() if body else None)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def blob_names(use_api=True):
    """Map model files (blobs) to their Ollama names.

    During historical analysis, deliberately rely only on manifests and names
    learned from the journal, so no running models or API requests are needed
    for long-term statistics.
    """
    names = {}
    if use_api:
        try:
            for m in api("/api/tags").get("models", []):
                mf = api("/api/show", {"model": m["name"]}).get("modelfile", "")
                f = re.search(r"^FROM \S*/(sha256-[0-9a-f]+)", mf, re.M)
                if f:
                    names[f.group(1)] = m["name"]
        except Exception:
            pass
    for f in glob.glob(os.path.join(MANIFESTS, "**", "*"), recursive=True):
        if not os.path.isfile(f):
            continue
        try:
            layers = json.load(open(f)).get("layers", [])
        except Exception:
            continue
        parts = os.path.relpath(f, MANIFESTS).split(os.sep)   # host/namespace/model/tag
        name = (parts[-2] if parts[1] == "library" else "/".join(parts[1:-1])) + ":" + parts[-1]
        for l in layers:
            if l.get("mediaType") == "application/vnd.ollama.image.model":
                names.setdefault(l["digest"].replace(":", "-"), name)
    return names


def name_of_blob(blob):
    global _blob_names
    if blob in _learned:
        return _learned[blob]
    if _history_offline:
        return _blob_names.get(blob, "?")
    if blob and blob not in _blob_names and time.time() - _blob_names.get("_t", 0) > 30:
        _blob_names = blob_names()
        _blob_names["_t"] = time.time()  # do not repeatedly search for deleted models
    return _blob_names.get(blob, "?")


def find_runners():
    """Return running llama-server port, slot count (-np), and model name."""
    try:
        out = subprocess.run(["pgrep", "-a", "llama-server"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return runners
    found = []
    for l in out.splitlines():
        port = re.search(r"--port (\d+)", l)
        model = re.search(r"--model \S*/(sha256-[0-9a-f]+)", l)
        np_ = re.search(r"(?:-np|--parallel) (\d+)", l)
        if port:
            found.append({"name": name_of_blob(model.group(1) if model else ""), "port": int(port.group(1)),
                          "np": int(np_.group(1)) if np_ else 1})
    return sorted(found, key=lambda r: r["name"])


def set_runners(new):
    """Adopt a new runner list and immediately mark slots of unloaded models idle.

    This prevents the display from continuing to show 'gen'/'prefill' until the
    next pgrep check (and beyond the stale deadline) after Ollama unloads a model.
    """
    global runners, task_model, guess_model, assigned
    gone = {r["name"] for r in runners} - {r["name"] for r in new}
    if gone:
        for k, s in slots.items():
            if k[0] in gone and s["state"] != "idle":
                s.update(state="idle", task=None)
        # Discard assignments to unloaded models: (slot-id, task) pairs are
        # traversed again by the next runner and would otherwise assign its log
        # lines to the old model.
        for d in (task_model, guess_model, assigned):
            for k in [k for k, v in d.items() if v in gone]:
                del d[k]
    runners = new


def poll_slots():
    """Query every runner's /slots and record (slot-id, task) -> model."""
    global _last_poll
    _last_poll = time.time()
    for r in runners:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{r['port']}/slots", timeout=0.3) as resp:
                for sl in json.load(resp):
                    if sl.get("id_task", -1) >= 0:
                        task_model[(sl["id"], sl["id_task"])] = r["name"]
        except Exception:
            pass


def track_runner(msg):
    """Track runner starts and stops from Ollama's own log lines."""
    global log_runners
    if 'msg="starting llama-server"' in msg:
        blob = re.search(r"--model \S*/(sha256-[0-9a-f]+)", msg)
        c = re.search(r" -c (\d+)", msg)
        np_ = re.search(r" (?:-np|--parallel) (\d+)", msg)
        n = int(np_.group(1)) if np_ else 1
        log_runners.append({"name": name_of_blob(blob.group(1) if blob else ""), "blob": blob.group(1) if blob else "",
                            "nctx": int(c.group(1)) // n if c else None, "last_task": -1})
    elif 'msg="template selection"' in msg and log_runners and log_runners[-1]["name"] == "?":
        # Immediately after startup, Ollama reports the model name. This also
        # identifies models whose model file the API no longer knows.
        m = re.search(r"model=(\S+)", msg)
        if m:
            name = base_name(m.group(1))
            log_runners[-1]["name"] = name
            if log_runners[-1]["blob"]:
                _learned[log_runners[-1]["blob"]] = name
    elif 'msg="Load failed"' in msg and log_runners:
        log_runners.pop()
    elif 'msg="loaded runners"' in msg:
        c = re.search(r"count=(\d+)", msg)
        if c:
            log_runners = log_runners[-int(c.group(1)):] if int(c.group(1)) else []


def guess_runner(nctx, task):
    """Guess a runner for a new request by context size and task numbers."""
    cand = [r for r in log_runners if r["nctx"] == nctx] or log_runners
    if not cand:
        return None
    below = [r for r in cand if r["last_task"] < task]
    r = max(below, key=lambda r: r["last_task"]) if below else min(cand, key=lambda r: r["last_task"])
    r["last_task"] = task
    return r


def model_of(sid, task, live, is_new):
    """Return the model for a request, fixed at startup and then retained.

    A (slot-id, task) pair can occur multiple times across runners in sequence.
    """
    key = (sid, task)
    current = pending.get(key)
    current_model = current.get("model") if current is not None else None
    # An already known pending assignment is authoritative for later lines.
    # A late /slots query cannot reset the model to "?" again.
    if not is_new and current_model not in (None, "?"):
        return current_model
    assigned_model = assigned.get(key)
    if is_new:
        # A new prompt starts a new lifecycle. Old assignments for the same
        # slot/task pair must not carry over to it.
        assigned.pop(key, None)
        task_model.pop(key, None)
        assigned_model = None
    if not is_new and assigned_model not in (None, "?"):
        m = assigned_model
    else:
        m = None
        if live:
            if is_new or key not in task_model:
                if time.time() - _last_poll > (0.05 if is_new else 0.2):  # refresh, throttled
                    poll_slots()
            m = task_model.get(key)
            if m is not None and m not in {r["name"] for r in runners}:  # discard mapping to an unloaded model
                m = None
            if m is None and len(runners) == 1:
                m = runners[0]["name"]
        m = m or guess_model.get(key) or (
            current_model if current_model not in (None, "?") else
            assigned_model if assigned_model not in (None, "?") else "?"
        )
        # Even an assignment learned later is stored permanently for this
        # request. It remains unknown only while it is unknown.
        if m != "?" or is_new:
            assigned[key] = m
    # An assignment learned only after the first progress belongs to the
    # existing request, not just to the next slot entry.
    if current is not None and current_model in (None, "?") and m != "?":
        current["model"] = m
    return m


def slot(model, i):
    return slots.setdefault((model, i), {"state": "idle", "task": None, "ts": 0})


def _request_should_count(info, account, incremental):
    """Return whether an observed request may be added to durable history.

    During an incremental read, a request must have displayed its start line in
    that read. Otherwise it may already have been counted before the saved
    journal position; an orphan stop/eval line is therefore only context.
    """
    return account and (
        not incremental or bool(info.get("start_after_position"))
    )


def _finish_pending(key, ts, account=True, incremental=False):
    """Account for a request without a stop as incomplete.

    When the same slot/task ID changes or an isolated journal analysis ends,
    known token counts must not simply be lost. The request deliberately gets
    no EUR equivalent because its end is unknown. Context-only requests are
    discarded without being added to the persisted totals.
    """
    info = pending.pop(key, None)
    if info is None:
        return
    info["incomplete"] = True
    info["task"] = key[1]
    start = info.get("start", ts)
    info["time"] = time.strftime("%H:%M:%S", time.localtime(start))
    if _request_should_count(info, account, incremental):
        count_today(info, start)
        done.appendleft(info)
    guess_model.pop(key, None)
    assigned.pop(key, None)


def note_journal(ts):
    """Record the time coverage of the read journal section."""
    history["journal_first"] = (
        ts if history["journal_first"] is None
        else min(history["journal_first"], ts)
    )
    history["journal_last"] = (
        ts if history["journal_last"] is None
        else max(history["journal_last"], ts)
    )


def _duplicate_line(raw, key=None, serial=None):
    """Detect identical journal lines from baseline and follow.

    Slot follow-up cells receive the lifecycle ID, so identical messages in a
    newly starting request remain distinguishable. Start lines are checked
    before the lifecycle changes. A later prompt with a new timestamp may reuse
    the same message; an exact cursor replay is discarded. The buffer is
    deliberately bounded so only a short cursor overlap is detected.
    """
    item = (key, serial, raw)
    if item in seen_lines:
        return True
    seen_lines.add(item)
    seen_line_order.append(item)
    while len(seen_line_order) > LINE_CACHE_SIZE:
        seen_lines.discard(seen_line_order.popleft())
    return False


def handle(raw, account=True, incremental=False):
    """Parse one journal line, optionally adding a new request to history.

    ``account=False`` is used for old journal context. ``incremental=True``
    additionally requires an observed start line, preventing an old request
    from being completed a second time after a cursor/timestamp boundary.
    """
    raw = raw.rstrip("\n")
    m = RE_LINE.match(raw)
    if not m:
        return
    ts, line = float(m.group(1)), m.group(2)
    note_journal(ts)
    live = ts > START - 5
    if "llama-server" in line or "loaded runners" in line or "Load failed" in line or "template selection" in line:
        if not _duplicate_line(raw):
            track_runner(line)
        return
    if not line.startswith("slot"):
        return
    m = RE_ID.search(line)
    if not m:
        return
    sid, task = int(m.group(1)), int(m.group(2))
    if task < 0:
        return
    rest = line[m.end():].lstrip(" |")
    if not any(r.search(rest) for r in RE_SLOTLINE):
        return
    # The slot line must receive its request key before duplicate checking.
    # Otherwise identical messages from different lifecycles could be confused.
    key = (sid, task)
    g = RE_NEW.search(rest)
    current = pending.get(key)
    last_done = completed_at.get(key)

    # After a stop, no non-start lines belong to the request anymore. This
    # prevents phantom pending entries from late journal lines. A new prompt,
    # however, may reuse the task ID with the same slot.
    if last_done is not None:
        if not g or ts < last_done:
            return

    # An old line must not overwrite a newer request. This also applies to
    # follow-up cells, not just to the request start.
    if current is not None and ts < current.get("start", float("-inf")):
        return

    serial = request_serial.get(key, 0)
    new_request = False
    if g:
        prompt = int(g.group(2))
        # The same start line during an open request is a cursor/format
        # overlap, not a new request.
        if (
            current is not None
            and ts == current.get("start")
            and current.get("prompt") == prompt
        ):
            return
        # Start lines from a cursor overlap must not create another request.
        # A prompt after a stop with a newer timestamp is explicitly a new
        # lifecycle. With completely identical timestamps, a replay cannot be
        # distinguished from a new request, so it is deduplicated for safety.
        # Start lines are cached independently of the lifecycle: the cursor
        # returns them again after an already read request.
        duplicate_start = _duplicate_line(raw, key)
        new_after_stop = (
            current is None and last_done is not None and ts > last_done
        )
        if duplicate_start and not new_after_stop:
            return
        new_request = True
    elif _duplicate_line(raw, key, serial):
        return

    if new_request:
        if current is not None:
            _finish_pending(
                key, ts, account=account, incremental=incremental
            )
        completed_at.pop(key, None)
        # The runner heuristic must also end with the old lifecycle. The
        # lifecycle ID prevents identical stop values from the old request from
        # being incorrectly treated as duplicates of the new request.
        request_serial[key] = serial + 1
        serial = request_serial[key]
        # Stop tuples belong to the current lifecycle. Old entries for this
        # slot/task pair are then useless and would otherwise make the cache
        # grow over the entire PGX run.
        seen_completions.difference_update(
            item for item in list(seen_completions)
            if item[0] == sid and item[1] == task
        )
        task_model.pop(key, None)
        guess_model.pop(key, None)
        assigned.pop(key, None)

    if g and key not in guess_model:
        r = guess_runner(int(g.group(1)), task)
        if r:
            guess_model[key] = r["name"]
    model = model_of(sid, task, live, new_request)
    if g and model != "?":  # carry the runner task counter even when /slots supplied the mapping
        for r in reversed(log_runners):
            if r["name"] == model:
                r["last_task"] = max(r["last_task"], task)
                break
    s = slot(model, sid)
    pend = lambda: pending.setdefault(
        key, {"slot": sid, "model": model, "start": ts}
    )

    if g:
        pend().setdefault("start", ts)
        if incremental:
            pend()["start_after_position"] = True
        pend()["prompt"] = int(g.group(2))
        s.update(state="prefill", task=task, prompt=int(g.group(2)), pp_prog=0.0,
                 pp_tps=None, ts=ts, n_gen=0, tg=None, tg3=None)
    elif RE_INIT.search(rest):
        s.update(state="gen", task=task, n_gen=0, tg=None, tg3=None, ts=ts)
    elif (g := RE_PP.search(rest)):
        s.update(state="prefill", task=task, pp_prog=float(g.group(2)), pp_tps=float(g.group(3)), ts=ts)
        # Even without a final eval line, progress values are known. They are
        # stored separately from final values and used later only when no final
        # value is available.
        info = pend()
        info["pp_progress"] = max(info.get("pp_progress", 0), int(g.group(1)))
    elif (g := RE_GEN.search(rest)):
        s.update(state="gen", task=task, n_gen=int(g.group(1)), tg=float(g.group(2)), tg3=float(g.group(3)), ts=ts)
        info = pend()
        info["gen_progress"] = max(info.get("gen_progress", 0), int(g.group(1)))
    elif (g := RE_PEVAL.search(rest)):
        pend()["pp"] = (int(g.group(2)), float(g.group(3)))
    elif (g := RE_EVAL.search(rest)):
        pend()["gen"] = (int(g.group(2)), float(g.group(3)), float(g.group(1)))
    elif (g := RE_DRAFT.search(rest)):
        pend()["draft"] = float(g.group(1))
    elif (stop := RE_STOP.search(rest)):
        completion = (sid, task, serial, ts, int(stop.group(1)))
        if completion in seen_completions:
            # A stop read twice must neither delete a new pending entry nor
            # change a newer slot state.
            return
        if current is not None and ts < current.get("start", float("-inf")):
            return
        seen_completions.add(completion)
        info = pending.pop(key, {"slot": sid, "model": model, "start": ts})
        info["task"], info["time"] = task, time.strftime("%H:%M:%S", time.localtime(ts))
        completed_at[key] = ts
        # Every newly observed stop is a completed request lifecycle, even
        # without an eval line (prefill-only or abort). Known tokens are
        # retained while request_usage() marks missing values as incomplete.
        # An incremental orphan stop may belong to an already counted request,
        # so it remains parser context and is not added to history again.
        if _request_should_count(info, account, incremental):
            count_today(info, ts)
            done.appendleft(info)
        guess_model.pop(key, None)
        assigned.pop(key, None)
        s.update(state="idle", task=None, ts=ts)


def request_tokens(info):
    """Return prompt/generation tokens and completeness for a request.

    Progress lines still provide known token values for a request whose end or
    final evaluation is missing. Final eval values take precedence over initial
    prompt values and progress values. Only `prompt`/`pp` and `gen` count as
    complete token information; progress values alone do not change that
    completeness status.
    """
    has_prompt = "prompt" in info or "pp" in info
    if "pp" in info:
        tin = info["pp"][0]
    elif "prompt" in info:
        tin = info["prompt"]
    else:
        tin = info.get("pp_progress", 0)
    tout = info["gen"][0] if "gen" in info else info.get("gen_progress", 0)
    incomplete = bool(info.get("incomplete")) or not has_prompt or "gen" not in info
    return tin, tout, incomplete


def request_usage(info):
    """Return counters and the known EUR equivalent for one Ollama request."""
    model = base_name(str(info.get("model") or "?"))
    tin, tout, incomplete = request_tokens(info)
    usage = common.empty_usage()
    usage.update(n=1, **{"in": tin, "out": tout})
    if model == "?":
        usage["unknown"] = 1
    cost = None
    # Only a complete request gets a new calculated cost.  In particular, do
    # not turn progress-only values or an unknown model into a partial price.
    # Ollama exposes no cache-creation or reasoning category here, so the
    # calculator receives all prompt tokens as uncached input and zero for the
    # other categories; reasoning, when present, remains part of output.
    if not incomplete:
        priced = usage_pricing.price_prompt_generation(model, tin, tout)
        if priced is not None and priced["costSource"] == "modelPriced":
            cost = priced["costEur"]
    if cost is None:
        usage["unpriced"] = 1
    else:
        usage["eur"] = cost
    if incomplete:
        usage["incomplete"] = 1
    return usage, cost


def record_history(info, ts, date, usage=None, cost=None):
    """Account for one request in the day, model, and total summaries."""
    if usage is None:
        usage, cost = request_usage(info)
    if cost is not None:
        info["eur"] = cost
    model = base_name(str(info.get("model") or "?"))
    buckets = (
        history["total"],
        history["models"].setdefault(model, common.empty_usage()),
        history["days"].setdefault(date, common.empty_usage()),
    )
    for bucket in buckets:
        common.add_usage(bucket, usage)
    history["first"] = ts if history["first"] is None else min(history["first"], ts)
    history["last"] = ts if history["last"] is None else max(history["last"], ts)


def count_today(info, ts):
    """Account for one completed request exactly once in day and history."""
    usage, cost = request_usage(info)
    if cost is not None:
        info["eur"] = cost
    date = time.strftime("%Y-%m-%d", time.localtime(ts))
    # Live and historical views use the same parser and path.
    # The daily value is derived from the history day bucket, not separately
    # reset at midnight.
    record_history(info, ts, date, usage=usage, cost=cost)
    current_date = time.strftime("%Y-%m-%d")
    if date == current_date:
        today.clear()
        today.update(history["days"][date])
        today["date"] = date


def _reset_history_parser(state=None, boot=None):
    """Reset parser state while retaining durable persisted history buckets."""
    global slots, done, pending, request_serial, seen_completions, completed_at
    global seen_lines, seen_line_order, today, runners, log_runners
    global task_model, guess_model, assigned, _blob_names, _learned
    global _last_poll, history, START, _history_offline
    slots = {}
    done = deque(maxlen=8)
    pending = {}
    request_serial = {}
    seen_completions = set()
    completed_at = {}
    seen_lines = set()
    seen_line_order = deque()
    runners = []
    log_runners = []
    task_model = {}
    guess_model = {}
    assigned = {}
    _blob_names = {}
    _learned = {}
    _last_poll = 0.0
    history = _normalize_history(state, boot=boot)
    date = time.strftime("%Y-%m-%d")
    today = dict(blank_usage(), date=date)
    if date in history["days"]:
        today.update(history["days"][date])
        today["date"] = date
    # All journal lines in a finite analysis are historical; no /slots queries
    # from the running backend are used for old requests.
    START = float("inf")
    _history_offline = True


def collect_history():
    """Incrementally read Ollama's journal without replaying saved requests.

    The persisted timestamp is a strict accounting boundary. Earlier lines
    still populate runner/model context, but ``account=False`` keeps them out
    of every EUR/token bucket. If no trustworthy boundary exists, the whole
    finite journal is context only and a gap is recorded instead of inventing
    costs for an unknown period.
    """
    boot = common.boot_time()
    _reset_history_parser(
        common.load_current_state("ollama-history"), boot=boot
    )
    position = history.get("journal_last")
    if not isinstance(position, (int, float)):
        position = None
    _blob_names.update(blob_names(use_api=False))
    _blob_names["_t"] = time.time()
    command = [
        "journalctl", "-u", "ollama", "-o", "short-unix", "--no-pager",
        "--show-cursor",
    ]
    if boot is not None:
        command += ["--since", f"@{boot}"]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    cursor = None
    saw_lines = False
    try:
        for line in process.stdout:
            if line.startswith("-- cursor: "):
                cursor = line[11:].strip()
                continue
            match = RE_LINE.match(line)
            if not match:
                continue
            ts = float(match.group(1))
            if boot is not None and ts < boot:
                continue
            saw_lines = True
            account = position is not None and ts > position
            try:
                handle(
                    line.rstrip("\n"), account=account, incremental=account
                )
            except Exception:
                history["errors"] += 1
    finally:
        process.stdout.close()
        returncode = process.wait()
    if returncode:
        raise RuntimeError(f"journalctl exited with status {returncode}")
    # Only requests whose start was observed after the saved boundary may be
    # finished as incomplete. Old pending requests remain context and are not
    # counted a second time.
    for key in list(pending):
        _finish_pending(
            key, history["journal_last"] or time.time(),
            account=position is not None, incremental=True,
        )
    if cursor:
        history["journal_cursor"] = cursor
    if position is None and saw_lines:
        _mark_history_gap()
    return history


def _history_main():
    """Provide the JSON interface for asynchronous analysis in the monitor.

    The child owns the complete read/modify/write transaction.  In particular,
    it must reload the state after acquiring the lock: a parent which saved its
    earlier snapshot here could overwrite requests recorded by another writer.
    """
    try:
        with common.state_lock("ollama-history"):
            result = collect_history()
            common.save_state("ollama-history", result)
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, "history": result}, ensure_ascii=False))
    return 0


class HistoryCollector:
    """Analyze the Ollama journal in a separate process without a live parser."""

    def __init__(self):
        self.result = _normalize_history(
            common.load_current_state("ollama-history"), boot=common.boot_time()
        )
        self.fresh = False
        self.error = None
        self.process = None
        self.thread = None
        self.last_start = 0.0
        self._lock = threading.Lock()
        self._closing = threading.Event()

    def current(self):
        """Prefer freshly read values over the persisted state."""
        if self.fresh:
            return self.result
        raw = common.load_current_state("ollama-history")
        if raw:
            return _normalize_history(raw, boot=common.boot_time())
        return self.result

    def start(self):
        """Update the journal in the background at most once per minute."""
        now = time.time()
        if self.thread is not None and self.thread.is_alive():
            return
        if self.thread is not None and now - self.last_start < 60:
            return
        self.last_start = now
        self.error = None
        self._closing.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            # Register the child while holding the same lock used by close().
            # Otherwise close() can snapshot process=None just before Popen and
            # return while a writer is starting.
            with self._lock:
                if self._closing.is_set():
                    return
                process = subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--history"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                self.process = process
            output, error_output = process.communicate()
            if self._closing.is_set():
                return
            data = json.loads(output)
            if process.returncode or not data.get("ok"):
                raise RuntimeError(
                    data.get("error") or error_output.strip()
                    or f"History process exited with status {process.returncode}"
                )
            self.result = _normalize_history(
                data["history"], boot=common.boot_time()
            )
            self.fresh = True
            # The child saved the reloaded state while holding the state lock.
            # Saving this parent's snapshot here could discard a newer update.
            self.error = None
        except Exception as error:
            if not self._closing.is_set():
                self.error = str(error)
        finally:
            with self._lock:
                self.process = None

    def close(self):
        """Stop a child and wait until it can no longer write history."""
        self._closing.set()
        with self._lock:
            process = self.process
            thread = self.thread
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
            if thread.is_alive() and process is not None:
                try:
                    if process.poll() is None:
                        process.kill()
                except OSError:
                    pass
                # A killed journal child closes its pipes and lets communicate()
                # return. Do not leave a writer running after the lock is closed.
                thread.join()
        with self._lock:
            self.process = None


_history_collector = None


def history_collector():
    """Provide a process-wide collector for both backend views."""
    global _history_collector
    if _history_collector is None:
        _history_collector = HistoryCollector()
    return _history_collector


def close_history_collector():
    """Close the process-wide collector during backend lifecycle cleanup."""
    if _history_collector is not None:
        _history_collector.close()


model_gb = 0.0  # total size of loaded models according to `ollama ps`


def model_name():
    global model_gb
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=3).stdout.splitlines()
        rows = [l.split() for l in out[1:] if l.strip()]
    except Exception:
        return "?"
    model_gb = sum(float(r[2]) * (1 / 1024 if r[3] == "MB" else 1) for r in rows if len(r) > 3)
    return ", ".join(r[0] for r in rows) or "no model loaded"


DONE_ROWS = 5
W = 64  # display width


def render(
    model, error=None, notice=None, ollama_history=None,
    vllm_history=None, history_loading=False, plain=False,
):
    now = time.time()
    if ollama_history is None:
        ollama_history = history if not history_loading else {}
    if vllm_history is None:
        vllm_history = common.load_current_state("vllm-history")
    o = common.system_header(model, model_gb)
    o.insert(1, common.api_line("Ollama", 11434))
    prices = [f"{short(r['name'])} {p[0]:g}/{p[1]:g}" for r in runners if (p := usage_pricing.eur_rates_for_model(r["name"]))]
    pl = f"API €/1M In/Out: {' · '.join(prices) if prices else 'not configured (PRICES)'}"
    o.append(pl if len(pl) <= W else pl[:W - 1] + '…')
    if error:
        o.append(f"{RED}Journal: {error}{RST}")
    if notice:
        o.append(f"{YEL}{notice}{RST}")
    o.append("")
    o.extend(common.cost_summary(ollama_history, vllm_history))
    o.append("")

    # --- Slots: fixed row count and fixed columns ---
    o.append(f"{BOLD}{'Model':<14}{'S':<2}{'Status':<8}{'t/s':>6} {'Avg t/s':>7}{'Tokens':>8}  {'Prefill':<15}{RST}")
    o.append("─" * W)
    total3 = total = eur_h = 0.0
    active = 0
    keys = [(r["name"], i) for r in runners for i in range(r["np"])]
    keys += sorted(k for k in slots if k not in keys and slots[k]["state"] != "idle"
                   and now - slots[k]["ts"] < STALE_S)  # e.g. "?"
    for key in keys:
        s = slots.get(key, {"state": "idle", "ts": 0})
        # Prefill of large prompts can run for a long time without a log line;
        # "stop processing" safely sets the state to idle.
        st = s["state"] if now - s["ts"] < (STALE_S if s["state"] == "gen" else 600) else "idle"
        if st == "gen":
            active += 1
            if s["tg3"] is None:  # generation is running; first measurement (~3 s) is pending
                row = f"{GRN}{'gen':<8}{'…':>7}{RST}{'…':>7}{'…':>8}  {'':<15}"
            else:
                total3 += s["tg3"]; total += s["tg"]
                if (p := usage_pricing.eur_rates_for_model(key[0])):
                    eur_h += s["tg3"] * 3600 / 1e6 * p[1]
                row = f"{GRN}{'gen':<8}{s['tg3']:>7.1f}{RST}{s['tg']:>7.1f}{s['n_gen']:>8}  {'':<15}"
        elif st == "prefill":
            active += 1
            pr, tps = s.get("pp_prog", 0), s.get("pp_tps")
            prog = f"{bar(pr)}{pr*100:>4.0f}%" if tps is not None else f"{'running …':<15}"
            row = f"{YEL}{'prefill':<8}{(f'{tps:.0f}' if tps is not None else '…'):>7}{RST}{'–':>7}" \
                  f"{s.get('prompt', 0):>8}  {YEL}{prog}{RST}"
        else:
            row = f"{'idle':<8}{'–':>7}{'–':>7}{'–':>8}  {'':<15}"
        o.append(f"{short(key[0]):<14}{key[1]:<2}{row}")
    if not keys:
        o.append("no model loaded")
    o.append("─" * W)
    o.append(f"{BOLD}{'Σ':<16}{f'{active} active':<8}{total3:>7.1f}{total:>7.1f}{RST}")
    o.append(f"API cost now {CYN}{eur(eur_h):>9}/h{RST}")
    o.append("")

    # --- Completed requests: always DONE_ROWS rows ---
    o.append(f"{BOLD}{'Time':<9}{'Model':<14}{'S':<2}{'Prompt':>6}{'PP/s':>6}{'Out':>6}{'t/s':>5} {'Draft':>5}{'Cost':>9}{RST}")
    o.append("─" * W)
    rows = list(done)[:DONE_ROWS]
    for d in rows:
        pp = d.get("pp"); g = d.get("gen")
        pp_tokens = pp[0] if pp else d.get("prompt", d.get("pp_progress"))
        pp_rate = pp[1] if pp else None
        gen_tokens = g[0] if g else d.get("gen_progress")
        gen_rate = g[1] if g else None
        dr = f"{d['draft']*100:.0f}%" if "draft" in d else "–"
        o.append(f"{d['time']:<9}{short(d.get('model', '?')):<14}{d['slot']:<2}"
                 f"{(pp_tokens if pp_tokens is not None else '–'):>6}"
                 f"{(f'{pp_rate:.0f}' if pp_rate is not None else '–'):>6}"
                 f"{(gen_tokens if gen_tokens is not None else '–'):>6}"
                 f"{(f'{gen_rate:.1f}' if gen_rate is not None else '–'):>6}"
                 f"{dr:>5}"
                 f"{(eur(d['eur']) if 'eur' in d else '–'):>9}")
    for _ in range(DONE_ROWS - len(rows)):
        o.append(f"{'':<9}{'·':<14}{'·':<2}{'·':>6}{'·':>6}{'·':>6}{'·':>6}{'·':>5}{'·':>9}")

    o.append("")
    # Subtle footer at the bottom: switching and quitting.
    o.append(common.control_hint())

    common.write_frame(o, plain=plain)


class OllamaBackend:
    """Collect Ollama logs through the common backend interface."""

    name = "ollama"

    def __init__(self):
        self.lines = queue.Queue()
        self.procs = []
        self.model = "?"
        self.last_model = 0.0
        self.last_history_save = 0.0
        self.error = None
        self.reader_thread = None
        self.ready = threading.Event()
        self.notice = None
        self.history_lock = None
        self._closing = threading.Event()
        self._closed = False

    def _save_history(self):
        """Save only while this backend owns the interprocess transaction."""
        if self.history_lock is None or not self.history_lock.acquired:
            return
        try:
            common.save_state("ollama-history", history)
        except OSError:
            pass

    def _handle_item(self, item):
        """Consume one queued line; return false for the reader sentinel."""
        if item is None:
            return False
        if isinstance(item, tuple):
            line, account = item
        else:
            # Keep compatibility with callers that inject plain log lines.
            line, account = item, True
        handle(line.rstrip("\n"), account=account, incremental=account)
        return True

    def _drain_items(self):
        """Consume all lines already queued by a stopped reader."""
        while True:
            try:
                item = self.lines.get_nowait()
            except queue.Empty:
                return
            # The sentinel only marks the end of the reader's output. Lines
            # before it must still be accounted before the final save.
            self._handle_item(item)

    def _stop_readers(self):
        """Stop journal readers and wait before the final history save."""
        self._closing.set()
        for process in list(self.procs):
            try:
                if process.poll() is None:
                    process.terminate()
            except (OSError, AttributeError):
                pass
        thread = self.reader_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
            if thread.is_alive():
                # A termination request can be delayed while journalctl is
                # starting. Kill the remaining child rather than saving while
                # its reader can still modify the parser state.
                for process in list(self.procs):
                    try:
                        if process.poll() is None:
                            process.kill()
                    except (OSError, AttributeError):
                        pass
                thread.join()
        # Also catch a process appended just after the first snapshot.
        for process in list(self.procs):
            try:
                if process.poll() is None:
                    process.terminate()
            except (OSError, AttributeError):
                pass

    def start(self):
        """Read the current boot and then start live following."""
        global START
        # A vLLM view may have a background collector. It must finish before
        # this process becomes the sole owner of the Ollama history transaction.
        close_history_collector()
        self.history_lock = common.state_lock("ollama-history")
        self.history_lock.acquire()
        self._closed = False
        self._closing.clear()
        self.lines = queue.Queue()
        self.procs = []
        self.reader_thread = None
        boot = common.boot_time()
        _reset_history_parser(
            common.load_current_state("ollama-history"), boot=boot
        )
        _blob_names.update(blob_names(use_api=False))
        _blob_names["_t"] = time.time()
        self.error = None
        self.ready.clear()

        def jc(*args):
            return subprocess.Popen(
                ["journalctl", "-u", "ollama", "-o", "short-unix", "--no-pager", *args],
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
            )

        def reader():
            global START, _history_offline
            try:
                if self._closing.is_set():
                    return
                position = history.get("journal_last")
                if not isinstance(position, (int, float)):
                    position = None
                initial_args = ["--since", f"@{boot}"] if boot is not None else []
                process = jc(*initial_args, "--show-cursor")
                self.procs.append(process)
                if self._closing.is_set():
                    process.terminate()
                cursor = None
                for line in process.stdout:
                    if self._closing.is_set():
                        break
                    if line.startswith("-- cursor: "):
                        cursor = line[11:].strip()
                        continue
                    match = RE_LINE.match(line)
                    account = False
                    if match:
                        ts = float(match.group(1))
                        account = position is not None and ts > position
                    try:
                        # Old lines provide parser context only. A request is
                        # counted only after its observed start is beyond the
                        # saved journal position.
                        handle(
                            line.rstrip("\n"), account=account,
                            incremental=account,
                        )
                    except Exception:
                        history["errors"] += 1
                if self._closing.is_set():
                    return
                if process.wait():
                    raise RuntimeError("journalctl history lookup failed")
                if cursor:
                    history["journal_cursor"] = cursor
                follow_position = history.get("journal_last")
                if not isinstance(follow_position, (int, float)):
                    follow_position = position

                # Manifests and names learned from the journal are sufficient
                # for new runners; no running Ollama API is needed for history.
                _blob_names.update(blob_names(use_api=False))
                _blob_names["_t"] = time.time()
                # The historical phase remains offline. For running runners,
                # the Ollama API may then be used to resolve model names.
                _history_offline = False
                set_runners(find_runners())
                poll_slots()
                START = time.time()
                self.ready.set()
                self._save_history()

                if self._closing.is_set():
                    return
                process = jc(
                    "-f",
                    *(["--after-cursor", cursor] if cursor else ["-n", "0"]),
                )
                self.procs.append(process)
                if self._closing.is_set():
                    process.terminate()
                for line in process.stdout:
                    if self._closing.is_set():
                        break
                    match = RE_LINE.match(line)
                    account = True
                    if match and follow_position is not None:
                        account = float(match.group(1)) > follow_position
                    # Carry the boundary decision with the line. The consumer
                    # must not re-read persisted history or replay old totals.
                    self.lines.put((line, account))
            except Exception as error:
                if not self._closing.is_set():
                    self.error = f"could not start journalctl: {error}"
                self.ready.set()
            finally:
                self.lines.put(None)

        self.reader_thread = threading.Thread(target=reader, daemon=True)
        self.reader_thread.start()
        self.model = model_name()
        self.last_model = time.time()

    def poll(self):
        """Process existing log lines and update periodic metadata."""
        if self.error or not self.ready.is_set():
            return
        # Limit each cycle so a very large log cannot block every render loop
        # indefinitely.
        for _ in range(1000):
            try:
                item = self.lines.get_nowait()
            except queue.Empty:
                break
            if not self._handle_item(item):
                self.error = (
                    "journalctl stopped – permission denied? Start it with sudo "
                    "or add the user to the systemd-journal group."
                )
                return
        now = time.time()
        if now - self.last_history_save >= 5:
            self._save_history()
            self.last_history_save = now
        if now - self.last_model > 15:
            self.model = model_name()
            self.last_model = now
            set_runners(find_runners())
        if now - _last_poll > 1:
            poll_slots()

    def render(self, plain=False):
        ready = self.ready.is_set()
        render(
            self.model, self.error, self.notice,
            ollama_history=history if ready else None,
            vllm_history=common.load_current_state("vllm-history"),
            history_loading=not ready,
            plain=plain,
        )

    def close(self):
        """Stop readers, drain their output, then save and release the lock."""
        if self._closed:
            return
        self._closed = True
        self._closing.set()
        try:
            self._stop_readers()
            self._drain_items()
            self._save_history()
        except Exception as error:
            self.error = f"could not finish Ollama history: {error}"
        finally:
            if self.history_lock is not None:
                self.history_lock.release()

    @property
    def failed(self):
        return self.error is not None


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--history":
        sys.exit(_history_main())
    sys.exit("Usage: python3 llm_top_ollama.py --history")
