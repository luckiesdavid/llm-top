#!/usr/bin/env python3
"""Shared display and formatting functions for llm-top.

The two backends provide different metrics. This module contains only code
shared by both views: system values, model names, prices, and terminal formatting.
"""
import datetime as dt
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections import deque


# Legacy reference prices in EUR per million tokens (input, output).
# Current T3 overrides are authoritative; this table is the fallback only.
# USD list prices are converted using 1 USD = 0.85 EUR.
USD_TO_EUR = 0.85
_USD_PRICES = {
    "qwen4:35b-a3b": (0.06, 0.36),
    "qwen3.8:27b": (0.50, 3.00),
    "qwen3-coder-next": (0.12, 0.80),
    "laguna-s-2.1": (0.09, 0.18),
    "inkling-2-mini": (0.15, 0.50),
    "bienenelfe-1.1": (0.41, 0.77),
    "gpt-oss:120b": (0.15, 0.60),
    "nemotron-3.5-super:120b": (0.20, 0.50),
    "mistral-small-4": (0.15, 0.60),
    "devstral-small-2": (0.10, 0.30),
    "deepseek-r1:32b": (0.29, 0.29),
    "qwen2.5-coder:0.5b": (0.10, 0.10),
}
PRICES = {
    key: tuple(value * USD_TO_EUR for value in prices)
    for key, prices in _USD_PRICES.items()
}
# Current T3 override for NemoChonk Nano, converted from USD/M.
PRICES["nemochonk-nano"] = (
    0.08925 * USD_TO_EUR,
    0.255 * USD_TO_EUR,
)
CACHED_PRICES = {
    "nemochonk-nano": 0.010625 * USD_TO_EUR,
    # Omitted cache-read rates in the current T3 overrides default to input.
    "qwen4:35b-a3b": 0.06 * USD_TO_EUR,
    "qwen3.8:27b": 0.10 * USD_TO_EUR,
    "qwen3-coder-next": 0.12 * USD_TO_EUR,
    "inkling-2-mini": 0.015 * USD_TO_EUR,
    "gpt-oss:120b": 0.015 * USD_TO_EUR,
}

# Map served names to the same input, output and cache rates as the base model.
_PRICE_ALIASES = {
    "qwen4-35b-a3b": "qwen4:35b-a3b",
    "qwen4-35b-a3b-bf16": "qwen4:35b-a3b",
    "qwen4-satellitedown": "qwen4:35b-a3b",
    "qwen3.8-nvfp4": "qwen3.8:27b",
    "qwen2.5-coder-0.5b": "qwen2.5-coder:0.5b",
}

DIM, BOLD, GRN, YEL, CYN, RED, RST = (
    "\033[2m", "\033[1m", "\033[32m", "\033[33m", "\033[36m",
    "\033[31m", "\033[0m",
)
LIGHT_GRN, LIGHT_RED = "\033[92m", "\033[91m"
# Dark gray is used only for the URL/backend line and the switch hint.
HINT = "\033[90m"


def control_hint():
    """Show only the menu navigation hint."""
    return f"{HINT}←=Menu{RST}"


ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def write_frame(lines, plain=False):
    """Write a view interactively or as plain text lines.

    ``plain`` is important for ``--once``, even when stdout is attached to a
    terminal. For redirected output, colors and cursor control codes are also
    removed so logs and downstream processing remain clean.
    """
    try:
        is_terminal = sys.stdout.isatty()
    except (OSError, ValueError):
        is_terminal = False
    if plain or not is_terminal:
        text = "\n".join(ANSI_ESCAPE.sub("", line) for line in lines)
        sys.stdout.write(text + "\n")
    else:
        sys.stdout.write(
            "\033[H" + "\033[K\n".join(lines) + "\033[K\n\033[0m\033[J"
        )
    sys.stdout.flush()


def base_name(name):
    """Simplify Hugging Face and Ollama registry names."""
    registry = re.match(
        r"^registry\.ollama\.ai/(?:[^/]+/)*(.+)$", name, re.I
    )
    if registry:
        name = registry.group(1)
    match = re.match(
        r"^(?:hf\.co|huggingface\.co)/[^/]+/(.+?)(?:-GGUF)?(?::.*)?$",
        name,
        re.I,
    )
    return match.group(1) if match else name


def _price_names(name):
    """Return possible keys without registry or namespace prefixes."""
    normalized = base_name(name).lower()
    model = normalized.rsplit("/", 1)[-1]
    return normalized, _PRICE_ALIASES.get(model.partition(":")[0], model)


def short(name):
    """Shorten a model name for a narrow terminal column."""
    base, _, tag = base_name(name).partition(":")
    tag = "" if tag == "latest" else tag.split("-")[0]
    parts = base.split("-")
    for length in range(len(parts), 0, -1):
        candidate = "-".join(parts[:length]) + (":" + tag if tag else "")
        if len(candidate) <= 13:
            return candidate
    return candidate[:13]


def price_of(name):
    """Find the configured price for a model name prefix."""
    for normalized in _price_names(name):
        for key, prices in PRICES.items():
            if normalized.startswith(key.lower()):
                return prices
    return None


def cached_price_of(name):
    """Return the configured cached-input token price, if available."""
    for normalized in _price_names(name):
        for key, price in CACHED_PRICES.items():
            if normalized.startswith(key.lower()):
                return price
    return None


def token_cost(prompt, generation, prices, cached_price=None, cached_prompt=0):
    """Calculate the API equivalent in EUR for token counts or token rates.

    ``cached_prompt`` is part of ``prompt``. A missing cache metric is treated
    as zero. If cached tokens exist without a configured cache price, the cost
    is unknown and is not estimated.
    """
    if prices is None or prompt is None or generation is None:
        return None
    cached_prompt = cached_prompt or 0
    if cached_prompt < 0 or cached_prompt > prompt:
        return None
    if cached_prompt and cached_price is None:
        return None
    cached_price = prices[0] if cached_price is None else cached_price
    return (
        (prompt - cached_prompt) * prices[0]
        + cached_prompt * cached_price
        + generation * prices[1]
    ) / 1000000


def ram():
    """Return ((used RAM in GB), (total RAM in GB))."""
    values = {}
    with open("/proc/meminfo") as handle:
        for line in handle:
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    return (
        (values["MemTotal"] - values["MemAvailable"]) / 1048576,
        values["MemTotal"] / 1048576,
    )


TEMPERATURE_WINDOW = 30 * 60
TEMPERATURE_WIDTH = 56
TEMPERATURE_HEIGHT = 6
TEMPERATURE_BACKGROUND = "\033[48;2;25;31;41m"
SPARK_CHARS = "▁▂▃▄▅▆▇█"

GRAPH_WIDTH_MIN = 8
GRAPH_WIDTH_MAX = 96
GRAPH_WIDTH_STEP = 4
GRAPH_HEIGHT_MIN = 2
GRAPH_HEIGHT_MAX = 12


class DisplaySettings:
    """Session-only display settings shared by both backend views."""

    def __init__(self):
        self.graph_width = TEMPERATURE_WIDTH
        self.graph_height = TEMPERATURE_HEIGHT
        self.graph_visible = True

    def change_width(self, direction):
        """Change the graph width by one step, clamped to a usable range."""
        self.graph_width = max(
            GRAPH_WIDTH_MIN,
            min(
                GRAPH_WIDTH_MAX,
                self.graph_width + direction * GRAPH_WIDTH_STEP,
            ),
        )

    def change_height(self, direction):
        """Change the graph height by one row, clamped to a usable range."""
        self.graph_height = max(
            GRAPH_HEIGHT_MIN,
            min(GRAPH_HEIGHT_MAX, self.graph_height + direction),
        )

    def toggle_graph(self):
        self.graph_visible = not self.graph_visible


# This deliberately lives in memory only. It survives backend switches within
# one llm-top process, but is not written to the XDG state directory.
display = DisplaySettings()

_gpu = {"time": 0.0, "value": None, "temperatures": deque()}


def _temperature_points(samples, now):
    """Filter and sort the measurements belonging to the visible window."""
    cutoff = now - TEMPERATURE_WINDOW
    points = sorted(
        (timestamp, temperature)
        for timestamp, temperature in samples
        if temperature is not None
        and cutoff <= timestamp <= now
    )
    if not points:
        return [], None, None
    return (
        points,
        min(value for _, value in points),
        max(value for _, value in points),
    )


def _temperature_values(points, count):
    """Interpolate measurements on an evenly spaced pixel grid."""
    if count <= 0:
        return []
    if len(points) == 1 or points[0][0] == points[-1][0]:
        return [points[0][1]] * count

    start = points[0][0]
    end = points[-1][0]
    values = []
    right = 0
    for column in range(count):
        fraction = column / (count - 1) if count > 1 else 1.0
        at = start + (end - start) * fraction
        while right < len(points) and points[right][0] < at:
            right += 1
        if right == 0:
            value = points[0][1]
        elif right == len(points):
            value = points[-1][1]
        else:
            left = right - 1
            t0, value0 = points[left]
            t1, value1 = points[right]
            if at <= t0:
                value = value0
            elif t1 == t0:
                value = value1
            else:
                value = value0 + (value1 - value0) * (at - t0) / (t1 - t0)
        values.append(value)
    return values


def temperature_graph(samples, now, width=TEMPERATURE_WIDTH):
    """Return a sparkline for at most 30 minutes with visible samples."""
    if width <= 0:
        return "", None, None
    points, low, high = _temperature_points(samples, now)
    if not points:
        return "", None, None
    if low == high or points[-1][0] == points[0][0]:
        return "▄" * width, low, high

    # Keep the original sparkline API for callers that only need one row.
    scale = len(SPARK_CHARS) - 1
    graph = []
    for value in _temperature_values(points, width):
        index = min(scale, int((value - low) / (high - low) * scale))
        graph.append(SPARK_CHARS[index])
    return "".join(graph), low, high


def temperature_graph_rows(
    samples, now, width=TEMPERATURE_WIDTH, height=TEMPERATURE_HEIGHT
):
    """Return a thin dotted line on the terminal character grid."""
    if width <= 0 or height <= 0:
        return [], None, None
    points, low, high = _temperature_points(samples, now)
    if not points:
        return [], low, high

    values = _temperature_values(points, width)
    if low == high:
        # Keep a constant temperature visible as a dotted horizontal line.
        ys = [height // 2] * width
    else:
        ys = [
            round((high - value) / (high - low) * (height - 1))
            for value in values
        ]

    # Connect adjacent measurements with a Bresenham path. Each cell contains
    # at most one small dot, so steep sections stay thin and font-independent.
    path = [(0, ys[0])]
    for x in range(1, width):
        x0, y0 = x - 1, ys[x - 1]
        x1, y1 = x, ys[x]
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sy = 1 if y0 < y1 else -1
        error = dx + dy
        while True:
            if path[-1] != (x0, y0):
                path.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            doubled = 2 * error
            if doubled >= dy:
                error += dy
                x0 += 1
            if doubled <= dx:
                error += dx
                y0 += sy
        if path[-1] != (x1, y1):
            path.append((x1, y1))

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for x, y in path:
        grid[y][x] = "·"
    return ["".join(row).rstrip() for row in grid], low, high


def gpu():
    """Read GPU values and store temperature for the 30-minute history."""
    now = time.time()
    if now - _gpu["time"] > 2:
        _gpu["time"] = now
        try:
            output = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            ).stdout
            values = []
            for item in output.splitlines()[0].split(","):
                try:
                    values.append(float(item.strip()))
                except ValueError:
                    values.append(None)
            _gpu["value"] = values
            if values and values[0] is not None:
                _gpu["temperatures"].append((now, values[0]))
        except (OSError, subprocess.SubprocessError, IndexError):
            _gpu["value"] = None
    while (
        _gpu["temperatures"]
        and now - _gpu["temperatures"][0][0] > TEMPERATURE_WINDOW
    ):
        _gpu["temperatures"].popleft()
    return _gpu["value"]


_net = {
    "time": 0.0,
    "previous": {},
    "rx": 0.0,
    "tx": 0.0,
    "interface": None,
    "speed": -1,
}


def _lan_ipv4():
    # A UDP connect selects the route's source address without sending data.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
    except OSError:
        return None


def _listening(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return True
    except OSError:
        return False


def api_line(backend, port, status=None):
    """Check the local bind separately from external firewall access."""
    if status:
        return f"{YEL}{backend} · {status}{RST}"
    lan = host = _lan_ipv4()
    if host and _listening(host, port):
        scope = "LAN"
    elif _listening("127.0.0.1", port):
        host, scope = "127.0.0.1", "local"
    else:
        return f"{YEL}{backend} · API offline{RST}"
    line = f"{LIGHT_GRN}{backend} active{RST} · OpenAI {scope} http://{host}:{port}/v1"
    if scope == "local" and lan:
        line += f" · LAN IP {lan}"
    return line


def _default_iface():
    try:
        output = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout
        match = re.search(r"\bdev (\S+)", output)
        return match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def net():
    """Return the smoothed Rx/Tx rate of the default-route interface."""
    now = time.time()
    try:
        current = {}
        with open("/proc/net/dev") as handle:
            next(handle)
            next(handle)
            for line in handle:
                name, rest = line.split(":", 1)
                values = rest.split()
                current[name.strip()] = (int(values[0]), int(values[8]))
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    if _net["interface"] not in current:
        default = _default_iface()
        _net["interface"] = (
            default if default in current else max(
                (name for name in current if name != "lo"),
                key=lambda name: sum(current[name]),
                default=None,
            )
        )
        _net["rx"] = _net["tx"] = 0.0
        if _net["interface"]:
            try:
                with open(f"/sys/class/net/{_net['interface']}/speed") as handle:
                    _net["speed"] = int(handle.read().strip())
            except (OSError, ValueError):
                _net["speed"] = -1
    interface = _net["interface"]
    if not interface:
        return None
    dt = now - _net["time"]
    if dt > 0 and interface in _net["previous"]:
        old_rx, old_tx = _net["previous"][interface]
        rx, tx = current[interface]
        alpha = dt / (dt + 4.0)
        _net["rx"] = (
            _net["rx"] * (1 - alpha) + max(0, rx - old_rx) / dt * alpha
            if rx >= old_rx else 0.0
        )
        _net["tx"] = (
            _net["tx"] * (1 - alpha) + max(0, tx - old_tx) / dt * alpha
            if tx >= old_tx else 0.0
        )
    _net["previous"] = current
    _net["time"] = now
    return interface, _net["rx"], _net["tx"], _net["speed"]


def byte_rate(value):
    """Format a byte rate for display."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}/s" if unit == "B" else f"{value:.1f} {unit}/s"
        value /= 1024.0


# The original Ollama code uses this name; both names are equivalent.
rate_fmt = byte_rate


def tok(value):
    """Format token counts compactly."""
    value = int(round(value))
    if value >= 1000000:
        return f"{value / 1000000:.1f}M"
    if value >= 1000:
        return f"{value / 1000:.0f}k"
    return str(value)


def bar(percent, width=10):
    """Return a progress bar without ANSI codes."""
    filled = int(round(max(0, min(1, percent)) * width))
    return "█" * filled + "░" * (width - filled)


def eur(value):
    """Format a euro amount compactly."""
    return f"{value:.4f}€" if value < 1 else f"{value:.2f}€"


USAGE_KEYS = ("n", "in", "out", "eur", "unpriced", "unknown", "incomplete")


def empty_usage():
    """Return empty counters for a request, model, or time-period summary."""
    return {key: 0.0 if key == "eur" else 0 for key in USAGE_KEYS}


def add_usage(target, source):
    """Add all counters from a source to a target sum."""
    for key in USAGE_KEYS:
        target[key] = target.get(key, 0) + source.get(key, 0)
    return target


def state_path(name):
    """Return the path for a small, non-sensitive llm-top history in XDG state."""
    root = os.environ.get(
        "LLM_TOP_STATE_DIR", os.path.expanduser("~/.local/state/llm-top")
    )
    return os.path.join(root, name + ".json")


class StateLock:
    """Serialize a complete read/modify/write transaction for one state file.

    The lock has a stable sidecar path.  Locking the JSON file itself would not
    work because ``save_state`` replaces that inode with ``os.replace``.
    """

    def __init__(self, name, blocking=True):
        self.path = state_path(name) + ".lock"
        self.blocking = blocking
        self.handle = None

    @property
    def acquired(self):
        return self.handle is not None

    def acquire(self):
        if self.acquired:
            return True
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        handle = open(self.path, "a+")
        flags = fcntl.LOCK_EX | (0 if self.blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(handle.fileno(), flags)
        except BlockingIOError:
            handle.close()
            return False
        except Exception:
            handle.close()
            raise
        self.handle = handle
        return True

    def release(self):
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self):
        if not self.acquire():
            raise BlockingIOError(f"State is already locked: {self.path}")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


def state_lock(name, blocking=True):
    """Return an interprocess lock for a state transaction."""
    return StateLock(name, blocking=blocking)


def load_state(name):
    """Read previously saved statistics and ignore corrupt data."""
    try:
        with open(state_path(name), encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def save_state(name, value):
    """Save statistics atomically so a restart cannot load partial JSON."""
    path = state_path(name)
    directory = os.path.dirname(path)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".llm-top-",
            delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def boot_time():
    """Return the current system boot's Unix timestamp, if readable."""
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("btime "):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def load_current_state(name):
    """Load persisted history without discarding totals from older boots.

    ``boot`` describes the validity of a backend's last measurement snapshot;
    it is not a filter for the durable EUR history. Backends which can calculate
    deltas must clear an old snapshot when the boot changes.
    """
    return load_state(name)


def _source_usage(history):
    if not isinstance(history, dict):
        return empty_usage()
    total = history.get("total")
    return total if isinstance(total, dict) else empty_usage()


def _history_range(history, ollama=False):
    if not isinstance(history, dict):
        return None
    if ollama:
        first = history.get("journal_first")
        last = history.get("journal_last")
        if first is None:
            first = history.get("first")
        if last is None:
            last = history.get("last")
    else:
        coverage = history.get("coverage") or {}
        first = coverage.get("first")
        last = coverage.get("last")
        if first is None:
            first = history.get("first")
        if last is None:
            last = history.get("last")
    if first is None or last is None:
        return None
    return (
        time.strftime("%d.%m. %H:%M", time.localtime(first)),
        time.strftime("%d.%m. %H:%M", time.localtime(last)),
    )


def _boot_label(value):
    return time.strftime("%d.%m. %H:%M", time.localtime(value))


def usage_notes(usage):
    """Return short notes about requests that cannot be priced."""
    notes = []
    for key, label in (
        ("unpriced", "no price"), ("unknown", "unknown model"),
        ("incomplete", "incomplete"),
    ):
        value = int(round(usage.get(key, 0) or 0))
        if value:
            notes.append(f"{value} {label}")
    return " · ".join(notes)


def _vllm_has_snapshots(history):
    """Return whether vLLM has measurement points and therefore deltas."""
    if not isinstance(history, dict):
        return False
    coverage = history.get("coverage") or {}
    try:
        return float(coverage.get("snapshots", 0) or 0) > 0
    except (TypeError, ValueError):
        return False


def _history_available(history, vllm_backend=False):
    """Return whether a backend has a usable persisted state."""
    if not isinstance(history, dict) or not history:
        return False
    # A vLLM state without a snapshot is only an empty baseline. Its EUR value
    # must therefore not look like a measured zero or a recalculation.
    if vllm_backend and "coverage" in history and not _vllm_has_snapshots(history):
        return False
    return True


def _day_usage(history, dates=None):
    """Sum daily values; ``dates=None`` means all stored days."""
    result = empty_usage()
    if not isinstance(history, dict):
        return result
    days = history.get("days") or {}
    if not isinstance(days, dict):
        return result
    for key, value in days.items():
        try:
            day = dt.date.fromisoformat(str(key))
        except (TypeError, ValueError):
            continue
        if dates is not None and day not in dates:
            continue
        if isinstance(value, dict):
            add_usage(result, value)
    return result


def _coverage_gaps(history):
    """Count gaps in the global vLLM coverage statistics."""
    if not isinstance(history, dict) or not _vllm_has_snapshots(history):
        return 0
    coverage = history.get("coverage") or {}
    if not isinstance(coverage, dict):
        return 0
    result = 0
    for key in (
        "baselines", "boundaries", "restarts", "incomplete",
        "new_groups", "missing_groups",
    ):
        try:
            result += int(coverage.get(key, 0) or 0)
        except (TypeError, ValueError):
            pass
    return result


def _period_gaps(history, dates=None):
    """Count known unassignable periods in a time period."""
    if not isinstance(history, dict):
        return 0
    day_gaps = history.get("day_gaps") or {}
    result = 0
    if isinstance(day_gaps, dict):
        for key, value in day_gaps.items():
            try:
                day = dt.date.fromisoformat(str(key))
                count = int(value or 0)
            except (TypeError, ValueError):
                continue
            if dates is None or day in dates:
                result += count
    # Older states can store gaps only in coverage. Use them only when no
    # day-level gaps exist so nothing is counted twice.
    if not result and dates is None:
        result = _coverage_gaps(history)
    return result


def _cost_amount(usage, available, partial):
    """Format a EUR value without backend or gap calculations."""
    if not available:
        return "…"
    amount = eur(usage["eur"])
    # >= is a known lower bound, not an estimated error value.
    return "≥" + amount if partial else amount


def _output_amount(usage, available, partial):
    """Format generated output tokens without backend or gap calculations."""
    if not available:
        return "…"
    amount = tok(usage["out"])
    return "≥" + amount if partial else amount


def cost_summary(ollama_history=None, vllm_history=None, now=None):
    """Return shared cost and output-token lines for the summary periods.

    Today and week sum only values assignable to individual days from **both**
    backends. ``total`` retains persisted history across PGX boots. Midnight
    and measurement gaps are not split or extrapolated; ``≥`` shows a known lower
    bound. Output tokens use the stored generated-token (``out``) counters.
    """
    now = time.time() if now is None else now
    today = dt.datetime.fromtimestamp(now).date()
    week_start = today - dt.timedelta(days=today.weekday())
    week_dates = {week_start + dt.timedelta(days=index) for index in range(7)}
    ollama_available = _history_available(ollama_history)
    vllm_available = _history_available(vllm_history, vllm_backend=True)
    available = ollama_available or vllm_available

    def values(dates=None, total=False):
        if total:
            o_usage = (
                _source_usage(ollama_history) if ollama_available
                else empty_usage()
            )
            v_usage = (
                _source_usage(vllm_history) if vllm_available
                else empty_usage()
            )
        else:
            o_usage = (
                _day_usage(ollama_history, dates) if ollama_available
                else empty_usage()
            )
            v_usage = (
                _day_usage(vllm_history, dates) if vllm_available
                else empty_usage()
            )
        usage = empty_usage()
        add_usage(usage, o_usage)
        add_usage(usage, v_usage)
        gaps = _period_gaps(ollama_history, dates)
        gaps += _period_gaps(vllm_history, dates)
        # Only day-level gaps can be assigned to a single period.
        # If global vLLM gaps have no day assignment, the sum is also only a
        # lower bound; the possible gap is not estimated.
        unassigned_gaps = (
            dates is not None and not gaps
            and (_coverage_gaps(ollama_history) + _coverage_gaps(vllm_history) > 0)
        )
        incomplete = any(
            usage.get(key, 0) for key in ("unpriced", "unknown", "incomplete")
        )
        partial = (
            not ollama_available or not vllm_available or bool(gaps)
            or bool(incomplete) or unassigned_gaps
        )
        return usage, partial

    parts = []
    output_parts = []
    for label, dates, total in (
        ("today", {today}, False),
        ("week", week_dates, False),
        # Persisted history is durable; only new deltas are added.
        ("total", None, True),
    ):
        usage, partial = values(dates, total)
        if total:
            # Even without a visible measurement gap, this is only the known
            # subtotal, never a claim of completeness for unobserved periods.
            partial = True
        parts.append(f"{label} {_cost_amount(usage, available, partial)}")
        output_parts.append(
            f"{label} {_output_amount(usage, available, partial)}"
        )
    # Keep corresponding periods in the same columns in both lines.
    for index in range(len(parts) - 1):
        width = max(len(parts[index]), len(output_parts[index]))
        parts[index] = parts[index].ljust(width)
        output_parts[index] = output_parts[index].ljust(width)
    return [" · ".join(parts), " · ".join(output_parts)]


def history_summary(ollama_history=None, vllm_history=None, details=False, now=None):
    """Compatibility wrapper; show details only when explicitly requested."""
    lines = cost_summary(ollama_history, vllm_history, now=now)
    if details:
        lines.extend(history_details(ollama_history, vllm_history))
    return lines


def history_details(ollama_history=None, vllm_history=None):
    """Return all stored model and daily values for detailed output."""
    lines = []
    for label, candidate in (("Ollama", ollama_history), ("vLLM", vllm_history)):
        if not isinstance(candidate, dict):
            continue
        models = candidate.get("models") or {}
        if models:
            lines.append(f"{label} models:")
            for name, usage in sorted(models.items()):
                text = (
                    f"  {name}: {eur(usage.get('eur', 0))} · "
                    f"{int(round(usage.get('n', 0)))} req. · "
                    f"{tok(usage.get('in', 0))} In · {tok(usage.get('out', 0))} Out"
                )
                notes = usage_notes(usage)
                lines.append(text + (f" · {notes}" if notes else ""))
        days = candidate.get("days") or {}
        if days:
            lines.append(f"{label} days:")
            for date, usage in sorted(days.items()):
                text = (
                    f"  {date}: {eur(usage.get('eur', 0))} · "
                    f"{int(round(usage.get('n', 0)))} req. · "
                    f"{tok(usage.get('in', 0))} In · {tok(usage.get('out', 0))} Out"
                )
                notes = usage_notes(usage)
                lines.append(text + (f" · {notes}" if notes else ""))
        day_gaps = candidate.get("day_gaps") or {}
        if day_gaps:
            lines.append(f"{label} measurement gaps:")
            for date, count in sorted(day_gaps.items()):
                lines.append(f"  {date}: {int(count)} unassignable period(s)")
    return lines


_service_status = {"time": 0.0, "value": None}


def _wechsel_lock_active():
    """Check whether a vLLM start script is blocking a model switch."""
    path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                        ".wechsel.lock")
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        return False
    return False


def ollama_service_status():
    """Show an Ollama lock or paused Ollama service during a vLLM switch."""
    now = time.monotonic()
    if now - _service_status["time"] < 5:
        return _service_status["value"]
    _service_status["time"] = now
    status = None
    if _wechsel_lock_active():
        status = "Ollama lock active · model switch in progress"
    else:
        try:
            ollama_active = subprocess.run(
                ["systemctl", "is-active", "--quiet", "ollama"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).returncode == 0
            if not ollama_active:
                containers = subprocess.run(
                    ["docker", "ps", "--format", "{{.Names}}"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                ).stdout.splitlines()
                if {"vllm", "nemochonk", "pgx-qwen"}.intersection(containers):
                    status = "Ollama paused · vLLM container active"
        except (OSError, subprocess.SubprocessError):
            pass
    _service_status["value"] = status
    return status


def system_header(title, model_gb=None):
    """Create the shared header with time, RAM, network, and GPU values."""
    lines = [f"{BOLD}{title}{RST}  {time.strftime('%H:%M:%S')}"]
    try:
        used, total = ram()
        percent = used / total
        color = GRN if percent < 0.75 else YEL if percent < 0.9 else RED
        model_text = (
            f"  Models {model_gb:.0f} GB"
            if model_gb is not None else ""
        )
        lines.append(
            f"RAM {color}{bar(percent, 16)}{RST} "
            f"{used:5.1f}/{total:.0f} GB {percent * 100:3.0f}%{model_text}"
        )
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        pass
    network = net()
    if network:
        _, rx, tx, _ = network
        lines.append(
            f"NET {CYN}↓ {byte_rate(rx)}{RST}  {CYN}↑ {byte_rate(tx)}{RST}"
        )
    gpu_values = gpu()
    if gpu_values:
        temperature, utilization, power, mhz = gpu_values
        temp_color = (
            GRN if (temperature or 0) < 70
            else YEL if (temperature or 0) < 85 else RED
        )
        lines.append(
            f"GPU {temp_color}"
            f"{f'{temperature:.0f} °C' if temperature is not None else '– °C':>6}{RST}  "
            f"Last {f'{utilization:.0f}' if utilization is not None else '–':>3} %  "
            f"{f'{power:.0f}' if power is not None else '–':>4} W  "
            f"{f'{mhz:.0f}' if mhz is not None else '–':>5} MHz"
        )
        if temperature is not None and display.graph_visible:
            graph, low, high = temperature_graph_rows(
                _gpu["temperatures"],
                time.time(),
                width=display.graph_width,
                height=display.graph_height,
            )
            if graph:
                range_text = (
                    f"Min/Max {low:.0f} °C" if low == high
                    else f"Min/Max {low:.0f}–{high:.0f} °C"
                )
                lines.append(
                    f"{DIM}GPU history{RST}  30 min  {range_text}"
                )
                scale_labels = [""] * len(graph)
                if low == high:
                    scale_labels[len(graph) // 2] = f"{low:.0f} °C"
                elif len(graph) == 1:
                    scale_labels[0] = f"{low:.0f}–{high:.0f} °C"
                else:
                    scale_labels[0] = f"{high:.0f} °C"
                    scale_labels[-1] = f"{low:.0f} °C"
                    middle = len(graph) // 2
                    if middle not in (0, len(graph) - 1):
                        scale_labels[middle] = f"{(low + high) / 2:.0f} °C"
                label_width = max(len(label) for label in scale_labels)
                scale_prefix = " " * (label_width + 1)
                lines.append(
                    f"{TEMPERATURE_BACKGROUND}{HINT}{scale_prefix}┌"
                    f"{'─' * display.graph_width}┐{RST}"
                )
                for index, row in enumerate(graph):
                    label = scale_labels[index]
                    lines.append(
                        f"{TEMPERATURE_BACKGROUND}{HINT}"
                        f"{label:>{label_width}} │{RST}"
                        f"{TEMPERATURE_BACKGROUND}{LIGHT_GRN}"
                        f"{row:<{display.graph_width}}{RST}"
                        f"{TEMPERATURE_BACKGROUND}{HINT}│{RST}"
                    )
                lines.append(
                    f"{TEMPERATURE_BACKGROUND}{HINT}{scale_prefix}└"
                    f"{'─' * display.graph_width}┘{RST}"
                )
    status = ollama_service_status()
    if status:
        paused = "Ollama paused"
        active = "vLLM container active"
        if status == f"{paused} · {active}":
            lines.append(
                f"{LIGHT_GRN}{active}{RST} · {LIGHT_RED}{paused}{RST}"
            )
        else:
            lines.append(f"{YEL}{status}{RST}")
    return lines
