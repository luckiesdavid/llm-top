#!/usr/bin/env python3
"""vLLM backend for llm-top.

Values come exclusively from the public Prometheus `/metrics` endpoint. vLLM
does not provide request or slot IDs there, so the display remains aggregated.
"""
import json
import os
import re
import sys
import time
import urllib.request
from collections import deque

import llm_top_common as common
from llm_top_common import BOLD, CYN, DIM, GRN, RED, RST, YEL
from llm_top_common import cached_price_of, control_hint, eur, price_of, short, system_header, tok, token_cost


DEFAULT_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
POLL_INTERVAL = 0.5
RATE_WINDOW = 3.0
W = 63  # compact table width

# Only these metrics are needed for grouping. Histogram buckets and _created
# measurements are excluded by their exact names.
METRIC_NAMES = {
    "vllm:prompt_tokens_total",
    "vllm:prompt_tokens_cached_total",
    "vllm:generation_tokens_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:request_success_total",
    "vllm:request_prompt_tokens_sum",
    "vllm:request_generation_tokens_sum",
    "vllm:request_prefill_kv_computed_tokens_sum",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_time_per_output_token_seconds_sum",
    "vllm:request_time_per_output_token_seconds_count",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:spec_decode_num_draft_tokens_total",
}

SAMPLE_RE = re.compile(r"^([^\s{]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\d+)?$")
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def _label_value(value):
    return value.replace(r"\n", "\n").replace(r'\"', '"').replace(r"\\", "\\")


def parse_metrics(text):
    """Convert Prometheus text to {(name, sorted labels): value}."""
    samples = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = SAMPLE_RE.match(line.strip())
        if not match:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = float(raw_value)
        except ValueError:
            continue
        labels = tuple(sorted(
            (key, _label_value(val)) for key, val in LABEL_RE.findall(raw_labels or "")
        ))
        samples[(name, labels)] = value
    return samples


def _group(labels):
    return labels.get("model_name", "?"), labels.get("engine", "?")


def metric_groups(samples):
    """Return all relevant (model, engine) groups, sorted."""
    groups = set()
    for (name, raw_labels), _ in samples.items():
        if name not in METRIC_NAMES:
            continue
        labels = dict(raw_labels)
        if "model_name" in labels:
            groups.add(_group(labels))
    return sorted(groups)


def metric_sum(samples, name, group=None):
    """Sum all additional labels of a metric."""
    total = 0.0
    found = False
    for (metric, raw_labels), value in samples.items():
        if metric != name:
            continue
        labels = dict(raw_labels)
        key = _group(labels)
        if group is not None and key != group:
            continue
        total += value
        found = True
    return total if found else None


def number(value, default=0.0):
    return default if value is None else value


COUNTER_METRICS = {
    "prompt": "vllm:prompt_tokens_total",
    "cached": "vllm:prompt_tokens_cached_total",
    "generation": "vllm:generation_tokens_total",
    "requests": "vllm:request_success_total",
}


def process_start(samples):
    """Read the server start from the process metric; without it, deltas are unsafe."""
    for (name, labels), value in samples.items():
        if name == "process_start_time_seconds" and not labels:
            return value
    return None


def counter_snapshot(samples, now, start=None):
    """Store only the aggregated counters needed for cost as a snapshot."""
    counters = []
    for group in metric_groups(samples):
        values = {}
        for key, name in COUNTER_METRICS.items():
            value = metric_sum(samples, name, group)
            if value is not None:
                values[key] = value
        if values:
            counters.append({
                "model": group[0], "engine": group[1], **values,
            })
    return {"ts": now, "start": start, "counters": counters}


def _usage(value):
    result = common.empty_usage()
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
        "total": common.empty_usage(),
        "models": {},
        "days": {},
        "day_gaps": {},
        "first": None,
        "last": None,
        "coverage": {
            "first": None, "last": None, "snapshots": 0,
            "restarts": 0, "boundaries": 0, "new_groups": 0,
            "missing_groups": 0, "incomplete": 0, "baselines": 0,
        },
        "last_snapshot": None,
    }


def _normalize_history(state):
    result = _new_history()
    if not isinstance(state, dict):
        return result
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
    coverage = state.get("coverage")
    if isinstance(coverage, dict):
        result["coverage"].update({
            key: coverage.get(key, value)
            for key, value in result["coverage"].items()
        })
    for key in ("first", "last"):
        result[key] = state.get(key)
    snapshot = state.get("last_snapshot")
    result["last_snapshot"] = snapshot if isinstance(snapshot, dict) else None
    return result


def _snapshot_groups(snapshot):
    if not isinstance(snapshot, dict):
        return {}
    return {
        (item.get("model", "?"), item.get("engine", "?")): item
        for item in snapshot.get("counters", [])
        if isinstance(item, dict)
    }


def _counter_delta(before, after, key, required=True):
    """Return a non-negative counter delta; None means unknown."""
    old = before.get(key)
    new = after.get(key)
    if old is None and new is None:
        return 0.0 if not required else None
    if old is None or new is None:
        return None
    delta = new - old
    return delta if delta >= 0 else None


def _add_history_usage(history, usage, model, date=None):
    common.add_usage(history["total"], usage)
    model_usage = _usage(history["models"].get(model))
    common.add_usage(model_usage, usage)
    history["models"][model] = model_usage
    if date is not None:
        day_usage = _usage(history["days"].get(date))
        common.add_usage(day_usage, usage)
        history["days"][date] = day_usage


class UsageTracker:
    """Persist vLLM deltas for today and the available PGX history.

    The first snapshot is only a baseline. Two snapshots from the same server
    start are needed for a delta, so old server counters and restarts are never
    invented as new local usage.
    """

    def __init__(self, state=None):
        self.state = _normalize_history(
            common.load_current_state("vllm-history") if state is None else state
        )
        self.previous = self.state.get("last_snapshot")
        self._last_save = 0.0
        self.save_error = None
        boot = common.boot_time()
        if boot is not None and self.state.get("boot") != boot:
            # A PGX reboot invalidates every counter delta. Keep all persisted
            # EUR/token buckets, but never subtract across that boundary.
            self.state["boot"] = boot
            self.state["last_snapshot"] = None
            self.previous = None
            self.state["coverage"]["incomplete"] += 1
            self._mark_day_gap(time.strftime("%Y-%m-%d"))

    def _save(self, now, force=False):
        if not force and now - self._last_save < 2.0:
            return
        try:
            common.save_state("vllm-history", self.state)
            self.save_error = None
        except OSError as error:
            # An unwritable state file must not break the live view; the values
            # remain available in memory.
            self.save_error = str(error)
        self._last_save = now

    def save(self):
        self._save(time.time(), force=True)

    def _mark_day_gap(self, date):
        if date:
            self.state["day_gaps"][date] = self.state["day_gaps"].get(date, 0) + 1

    def _record_deltas(self, before_snapshot, after_snapshot, date=None):
        before = _snapshot_groups(before_snapshot)
        after = _snapshot_groups(after_snapshot)
        coverage = self.state["coverage"]
        gap = False
        for group in before.keys() - after.keys():
            coverage["missing_groups"] += 1
            gap = True
        for model, engine in after:
            if (model, engine) not in before:
                coverage["new_groups"] += 1
                gap = True
                continue
        for (model, engine), current in after.items():
            previous = before.get((model, engine))
            if previous is None:
                continue
            deltas = {
                key: _counter_delta(previous, current, key, required=key != "cached")
                for key in COUNTER_METRICS
            }
            # A negative counter or a newly missing metric makes the whole
            # group delta uncertain; no part of it is estimated.
            if any(value is None for value in deltas.values()):
                if any(
                    key in previous and key in current
                    and current[key] < previous[key]
                    for key in COUNTER_METRICS
                ):
                    coverage["restarts"] += 1
                else:
                    coverage["incomplete"] += 1
                gap = True
                continue
            activity = any(
                deltas[key]
                for key in ("prompt", "cached", "generation", "requests")
            )
            if not activity:
                continue
            usage = common.empty_usage()
            requests = deltas["requests"]
            usage["n"] = requests
            usage["in"] = deltas["prompt"]
            usage["out"] = deltas["generation"]
            if model == "?":
                usage["unknown"] = max(1, int(round(requests)))
            cached = deltas["cached"]
            if cached > deltas["prompt"]:
                usage["incomplete"] = 1
                coverage["incomplete"] += 1
                cost = None
                gap = True
            else:
                cost = common.token_cost(
                    deltas["prompt"], deltas["generation"],
                    common.price_of(model), common.cached_price_of(model), cached,
                )
            if cost is None:
                usage["unpriced"] = max(1, int(round(requests)))
            else:
                usage["eur"] = cost
            _add_history_usage(self.state, usage, model, date)
        if gap and date:
            self._mark_day_gap(date)

    def add(self, samples, now=None, server_start=None):
        """Process a metric snapshot and persist it."""
        now = time.time() if now is None else now
        start = process_start(samples) if server_start is None else server_start
        current = counter_snapshot(samples, now, start)
        new_date = time.strftime("%Y-%m-%d", time.localtime(now))
        if not current["counters"]:
            # Without complete counters, the next delta is also uncertain.
            # Do not use the old snapshot as a continuation, and persist this
            # uncertainty as well.
            if self.previous is not None or self.state["coverage"]["snapshots"]:
                self.state["coverage"]["incomplete"] += 1
                self._mark_day_gap(new_date)
            self.previous = None
            self.state["last_snapshot"] = None
            self._save(now, force=True)
            return None
        coverage = self.state["coverage"]
        if coverage["first"] is None:
            coverage["first"] = now
            self.state["first"] = now
        coverage["last"] = now
        self.state["last"] = now
        coverage["snapshots"] += 1
        previous = self.previous
        valid_previous = (
            isinstance(previous, dict)
            and isinstance(previous.get("ts"), (int, float))
        )
        old_date = new_date
        if valid_previous:
            old_date = time.strftime(
                "%Y-%m-%d", time.localtime(previous["ts"])
            )
        if not valid_previous:
            # The first snapshot is only a baseline. Without it, neither server
            # start nor midnight values can be reconstructed.
            if previous is not None:
                coverage["incomplete"] += 1
            coverage["baselines"] += 1
            self._mark_day_gap(new_date)
        elif (
            previous.get("start") is not None
            and start is not None
            and previous.get("start") == start
            and now >= previous["ts"]
        ):
            if old_date == new_date:
                self._record_deltas(previous, current, new_date)
            else:
                # The total and model sums contain only the observed delta.
                # The split before/after midnight for the day is unknown and
                # is therefore not estimated.
                self._record_deltas(previous, current)
                coverage["boundaries"] += 1
                self._mark_day_gap(old_date)
                self._mark_day_gap(new_date)
        else:
            if (
                previous.get("start") is not None
                and start is not None
                and previous.get("start") != start
            ):
                coverage["restarts"] += 1
            else:
                coverage["incomplete"] += 1
            # Unassignable time can also make today incomplete.
            self._mark_day_gap(new_date)
        self.previous = current
        self.state["last_snapshot"] = current
        self._save(now, force=not valid_previous)
        return current

    def today(self, date=None):
        date = date or time.strftime("%Y-%m-%d")
        return _usage(self.state["days"].get(date))

    def today_gap(self, date=None):
        date = date or time.strftime("%Y-%m-%d")
        return self.state["day_gaps"].get(date, 0)

    def history(self):
        return self.state


def spec_acceptance(samples, group):
    accepted = metric_sum(samples, "vllm:spec_decode_num_accepted_tokens_total", group)
    drafted = metric_sum(samples, "vllm:spec_decode_num_draft_tokens_total", group)
    if accepted is None or not drafted:
        return None
    return accepted / drafted


def completed_stats(samples, group):
    """Aggregate histogram values for completed requests."""
    count = metric_sum(samples, "vllm:request_success_total", group)
    prompt = metric_sum(samples, "vllm:request_prompt_tokens_sum", group)
    generation = metric_sum(samples, "vllm:request_generation_tokens_sum", group)
    prefill_tokens = metric_sum(
        samples, "vllm:request_prefill_kv_computed_tokens_sum", group)
    prefill_time = metric_sum(
        samples, "vllm:request_prefill_time_seconds_sum", group)
    tpt_count = metric_sum(
        samples, "vllm:request_time_per_output_token_seconds_count", group)
    tpt_sum = metric_sum(
        samples, "vllm:request_time_per_output_token_seconds_sum", group)
    return {
        "count": count,
        "prompt_avg": prompt / count if count and prompt is not None else None,
        "generation_avg": generation / count if count and generation is not None else None,
        "prefill_rate": prefill_tokens / prefill_time
        if prefill_tokens is not None and prefill_time else None,
        "output_rate": tpt_count / tpt_sum if tpt_count is not None and tpt_sum else None,
        "spec": spec_acceptance(samples, group),
    }


class RateTracker:
    """Compute rolling counter deltas over roughly three seconds."""

    def __init__(self):
        self.history = deque()

    def add(self, samples, now):
        self.history.append((now, samples))
        while len(self.history) > 2 and now - self.history[0][0] > RATE_WINDOW + 3:
            self.history.popleft()

    def rate(self, name, group):
        if len(self.history) < 2:
            return None
        now, current = self.history[-1]
        target = now - RATE_WINDOW
        old = None
        for snapshot in self.history:
            if snapshot[0] <= target:
                old = snapshot
            else:
                break
        if old is None:
            old = self.history[0]
        if old[1] is current:
            return None
        dt = now - old[0]
        if dt < 0.75:
            return None
        before = metric_sum(old[1], name, group)
        after = metric_sum(current, name, group)
        if before is None or after is None:
            return None
        delta = after - before
        return delta / dt if delta >= 0 else None


class Monitor:
    def __init__(self, url, api_key=None):
        self.url = url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
        self.tracker = RateTracker()
        self.usage = UsageTracker()
        self.samples = {}
        self.models = []
        self.version = ""
        self.load = None
        self.error = None
        self.swap_status = ""
        self.upstream = None
        self.last_metadata = 0.0

    def fetch(self, path):
        headers = {"Authorization": "Bearer " + self.api_key} if self.api_key else {}
        request = urllib.request.Request((self.upstream or self.url) + path, headers=headers)
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.read().decode("utf-8", "replace")

    def refresh_metadata(self):
        try:
            data = json.loads(self.fetch("/v1/models"))
            self.models = [m.get("id", "?") for m in data.get("data", [])]
        except Exception:
            pass
        try:
            raw_version = self.fetch("/version").strip()
            try:
                decoded = json.loads(raw_version)
                self.version = (
                    decoded.get("version", raw_version)
                    if isinstance(decoded, dict) else str(decoded)
                )
            except json.JSONDecodeError:
                self.version = raw_version
        except Exception:
            pass
        try:
            self.load = json.loads(self.fetch("/load")).get("server_load")
        except Exception:
            pass
        self.last_metadata = time.monotonic()

    def poll(self):
        self.upstream = None
        self.swap_status = ""
        if self.url in ("http://127.0.0.1:8000", "http://localhost:8000"):
            try:
                running = json.loads(self.fetch("/running"))["running"]
            except (OSError, ValueError, KeyError, TypeError):
                running = None
            if running is not None:
                active = next((m for m in running if m.get("proxy") ==
                               "http://127.0.0.1:18000"), {})
                name = active.get("model")
                if not name or active.get("state") != "ready":
                    self.models = [name] if name else []
                    self.samples = {}
                    self.error = self.load = None
                    self.version = ""
                    self.last_metadata = 0
                    self.swap_status = ("llama-swap · " + active["state"] if name
                                        else "llama-swap · ← Menü · Switch to vLLM")
                    return
                self.upstream = "http://127.0.0.1:18000"
                if self.models != [name]:
                    self.models = [name]
                    self.last_metadata = 0
        samples = parse_metrics(self.fetch("/metrics"))
        if not samples:
            raise ValueError("no readable Prometheus samples")
        self.samples = samples
        self.tracker.add(samples, time.monotonic())
        self.usage.add(samples, time.time())
        self.error = None
        if time.monotonic() - self.last_metadata > 15:
            self.refresh_metadata()

    def groups(self):
        groups = metric_groups(self.samples)
        known_models = {model for model, _ in groups}
        groups += sorted(
            (model, "?") for model in self.models if model not in known_models
        )
        return sorted(groups)


def _count_cell(value):
    return str(int(round(value))) if value is not None else "–"


def _token_cell(value):
    return tok(value) if value is not None else "–"


def _percent_cell(value):
    return f"{value * 100:3.0f}%" if value is not None else "–"


def _rate_cell(value, pending=False):
    if value is None:
        return "…" if pending else "–"
    return f"{value:.1f}" if value < 1000 else f"{value:.0f}"


def api_line(monitor):
    status = "API error" if monitor.error else getattr(monitor, "swap_status", "")
    if monitor.url in ("http://127.0.0.1:8000", "http://localhost:8000"):
        return common.api_line("vLLM", 8000, status)
    return f"vLLM · {status or 'active'} · OpenAI {monitor.url.rstrip('/')}/v1"


def render(monitor, notice=None, plain=False):
    models = monitor.models or sorted({group[0] for group in monitor.groups()})
    title = ", ".join(models) if models else "vLLM"
    lines = system_header(title)
    lines.insert(1, api_line(monitor))
    load = f"Load {monitor.load}" if monitor.load is not None else ""
    details = " · ".join(
        part for part in (load, "aggregated /metrics values") if part
    )
    lines.append(f"{DIM}{getattr(monitor, 'swap_status', '') or details}{RST}")
    if monitor.error:
        lines.append(f"{RED}API: {monitor.error}{RST}")
    if notice:
        lines.append(f"{YEL}{notice}{RST}")
    lines.append("")

    # Ollama history is read jointly for both backend views.
    # Freshly read state takes precedence over persisted state.
    from llm_top_ollama import history_collector
    collector = history_collector()
    collector.start()
    ollama_history = collector.current()
    lines.extend(common.cost_summary(ollama_history, monitor.usage.history()))
    if collector.error:
        lines.append(f"{YEL}Ollama history: {collector.error}{RST}")
    lines.append("")

    header = (
        f"{'Model':<13} {'Eng':<4}{'Run':>3} {'Wait':>4} "
        f"{'Out t/s':>7} {'Avg t/s':>7} {'Prefill':>8} {'KV':>5} {'Spec':>5}"
    )
    lines.append(f"{BOLD}{header}{RST}")
    lines.append("─" * W)
    rows = []
    for model, engine in monitor.groups():
        group = (model, engine)
        running = metric_sum(monitor.samples, "vllm:num_requests_running", group)
        waiting = metric_sum(monitor.samples, "vllm:num_requests_waiting", group)
        live_output = monitor.tracker.rate("vllm:generation_tokens_total", group)
        live_prefill = monitor.tracker.rate("vllm:prompt_tokens_total", group)
        stats = completed_stats(monitor.samples, group)
        kv = metric_sum(monitor.samples, "vllm:kv_cache_usage_perc", group)
        row = {
            "model": model,
            "engine": engine,
            "running": running,
            "waiting": waiting,
            "live_output": live_output,
            "live_prefill": live_prefill,
            "stats": stats,
        }
        rows.append(row)
        color = GRN if number(running) > 0 else YEL if number(waiting) > 0 else ""
        text = (
            f"{short(model):<13} {engine:<4}{_count_cell(running):>3} "
            f"{_count_cell(waiting):>4} {_rate_cell(live_output, True):>7} "
            f"{_rate_cell(stats['output_rate']):>7} {_rate_cell(live_prefill, True):>8} "
            f"{_percent_cell(kv):>5} {_percent_cell(stats['spec']):>5}"
        )
        lines.append(color + text + RST)
    if not rows:
        lines.append("no vLLM metrics available")
    lines.append("─" * W)
    lines.append("no request/slot IDs in /metrics")

    # The hourly rate remains a snapshot from two metric samples.
    cached_metric_present = metric_sum(
        monitor.samples, "vllm:prompt_tokens_cached_total") is not None
    api_hour = 0.0
    live_priced = False
    for row in rows:
        group = (row["model"], row["engine"])
        prices = price_of(row["model"])
        cached_price = cached_price_of(row["model"])
        live_cached = None
        if cached_metric_present:
            live_cached = monitor.tracker.rate(
                "vllm:prompt_tokens_cached_total", group)
        elif prices is not None:
            # Older vLLM versions lack the cache metric; in that case, use the
            # normal input price for all prompt tokens.
            live_cached = 0.0
        if (
            prices is not None
            and row["live_prefill"] is not None
            and row["live_output"] is not None
            and (live_cached is not None or not cached_metric_present)
        ):
            live_cost = token_cost(
                row["live_prefill"], row["live_output"], prices,
                cached_price, live_cached or 0,
            )
            if live_cost is not None:
                api_hour += live_cost * 3600
                live_priced = True

    api_text = eur(api_hour) + "/h" if live_priced else "–"
    lines.append(f"API cost now {CYN}{api_text:>9}{RST}")
    lines.append("")

    lines.append(f"{BOLD}Completed requests (aggregated since vLLM started){RST}")
    completed_header = (
        f"{'Model':<13} {'Eng':<3}{'Req.':>5} {'Prompt':>8}"
        f"{'Out avg':>8}{'PP/s':>8}{'Out t/s':>8}{'Spec':>8}"
    )
    lines.append(f"{BOLD}{completed_header}{RST}")
    lines.append("─" * W)
    for row in rows:
        stats = row["stats"]
        text = (
            f"{short(row['model']):<13} {row['engine']:<3}{_count_cell(stats['count']):>6}"
            f"{_token_cell(stats['prompt_avg']):>8}{_token_cell(stats['generation_avg']):>8}"
            f"{_rate_cell(stats['prefill_rate']):>8}{_rate_cell(stats['output_rate']):>8}"
            f"{_percent_cell(stats['spec']):>8}"
        )
        lines.append(text)
    if not rows:
        lines.append("–")
    lines.append("PP/s = Prefill tokens / Prefill time;")
    lines.append("Out t/s = harmonic mean of request values.")

    lines.append("")
    # Subtle footer at the bottom: switching and quitting.
    lines.append("")
    lines.append(control_hint())
    common.write_frame(lines, plain=plain)


class VllmBackend:
    """Common backend interface for the shared program."""

    name = "vllm"

    def __init__(self, url=DEFAULT_URL):
        self.monitor = Monitor(url)
        self.notice = None

    def start(self):
        pass

    def poll(self):
        try:
            self.monitor.poll()
        except Exception as error:
            self.monitor.error = str(error)

    def render(self, plain=False):
        render(self.monitor, self.notice, plain=plain)

    def close(self):
        self.monitor.usage.save()

    @property
    def failed(self):
        return bool(self.monitor.error and not self.monitor.samples)
