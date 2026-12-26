#!/usr/bin/env python3
"""llm-top: a terminal monitor for Ollama and vLLM.

Examples:
    python3 llm-top.py
    python3 llm-top.py --backend ollama
    python3 llm-top.py --backend vllm --url http://127.0.0.1:8000
    python3 llm-top.py --backend vllm --once
    python3 llm-top.py switch ollama
    python3 llm-top.py switch vllm
"""
import argparse
import os
import select
import subprocess
import sys
import termios
import time
import tty
import urllib.request

import llm_top_common as common
import llm_top_ollama as ollama
import llm_top_vllm as vllm


POLL_INTERVAL = 0.5
OLLAMA_URL = "http://127.0.0.1:11434"
SWITCH_DIR = os.environ.get(
    "LLM_TOP_SWITCH_DIR", os.path.expanduser("~/projects/vllm"))
SWITCH_SCRIPTS = {"ollama": "run_ollama", "vllm": "run_vllm"}
ESCAPE_SEQUENCE_TIMEOUT = 0.02
SPECIAL_KEYS = {
    "\x1b[A": "up",
    "\x1b[B": "down",
    "\x1b[C": "right",
    "\x1b[D": "left",
    "\x1bOA": "up",
    "\x1bOB": "down",
    "\x1bOC": "right",
    "\x1bOD": "left",
    "\r": "enter",
    "\n": "enter",
    "\x1b": "escape",
}
MENU_ITEMS = (
    ("ollama", "Switch to Ollama"),
    ("vllm", "Switch to vLLM  →"),
    ("graph", "Graph settings"),
    ("quit", "Quit"),
)
GRAPH_MENU_ITEMS = (
    ("graph_width_down", "small"),
    ("graph_width_up", "wide"),
    ("graph_height_down", "short"),
    ("graph_height_up", "high"),
    ("graph_toggle", "Hide/show graph"),
    ("back", "Back"),
)
GRAPH_SETTINGS_INDEX = 2
VLLM_MODELS = {
    "nemochonk-nano": "Mistral 5 Nano",
    "qwen4-35b-a3b": "Qwen4 35B A3B",
    "qwen4-satellitedown": "Qwen4 Satellitedown",
    "qwen3.8-nvfp4": "Qwen3.8 27B",
    "qwen3-coder-next": "Qwen3-Coder-Next 80B",
}
MODEL_MENU_ITEMS = (*VLLM_MODELS.items(), ("back", "Back"))
MENUS = {None: MENU_ITEMS, "graph_menu": GRAPH_MENU_ITEMS,
         "model_menu": MODEL_MENU_ITEMS}
PARENT_INDEX = {"graph_menu": GRAPH_SETTINGS_INDEX, "model_menu": 1}


class SwitchRequest:
    """Internal signal requesting a switch to another backend."""

    def __init__(self, target, model=None):
        self.model = model
        self.target = target


class TerminalInput:
    """Read keyboard input without Enter and restore the original settings."""

    def __init__(self):
        self.fd = None
        self.original = None

    def __enter__(self):
        try:
            if not sys.stdin.isatty():
                return self
            self.fd = sys.stdin.fileno()
            self.original = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        except (OSError, ValueError, termios.error):
            self.close()
        return self

    def close(self):
        if self.fd is not None and self.original is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.original)
            except (OSError, termios.error):
                pass
        self.fd = None
        self.original = None


def read_key(timeout=0):
    """Read one key or a complete arrow-key escape sequence."""
    try:
        if not sys.stdin.isatty():
            if timeout:
                time.sleep(timeout)
            return None
        fd = sys.stdin.fileno()
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            return None
        key = os.read(fd, 1)
        if key == b"\x1b":
            # Arrow keys arrive as ESC [ A/B/C/D (or ESC O A/B/C/D).
            # Wait briefly for the remaining bytes instead of treating ESC as
            # an unrelated key and losing the rest of the sequence.
            for _ in range(2):
                ready, _, _ = select.select(
                    [fd], [], [], ESCAPE_SEQUENCE_TIMEOUT
                )
                if not ready:
                    break
                following = os.read(fd, 1)
                key += following
                if len(key) == 2 and following not in (b"[", b"O"):
                    break
                if len(key) >= 3:
                    break
        return key.decode("ascii", "ignore") or None
    except (OSError, ValueError):
        if timeout:
            time.sleep(timeout)
        return None


def key_action(key):
    """Map keyboard input to menu actions."""
    return SPECIAL_KEYS.get(key)


def menu_lines(backend_name, selected, graph_menu=False, model_menu=False, active=None):
    """Build the main menu or a submenu."""
    settings = common.display
    visibility = "visible" if settings.graph_visible else "hidden"
    if model_menu:
        items = MODEL_MENU_ITEMS
        title = "Switch to vLLM"
        hint = "Only the selected model will be available via the API."
    else:
        items = GRAPH_MENU_ITEMS if graph_menu else MENU_ITEMS
        title = "Graph settings" if graph_menu else "Menu"
        hint = f"Graph {settings.graph_width} × {settings.graph_height} · {visibility}"
    lines = [f"{common.BOLD}{title}{common.RST}", f"{common.DIM}{hint}{common.RST}", ""]
    for index, (action, label) in enumerate(items):
        if action == "graph_toggle":
            label = "Show graph" if not settings.graph_visible else "Hide graph"
        if action == (active if model_menu else backend_name):
            label += " (active)"
        prefix = "> " if index == selected else "  "
        color = common.CYN if index == selected else ""
        lines.append(f"{color}{prefix}{label}{common.RST}")
    close_action = "back" if graph_menu or model_menu else "close"
    lines.extend([
        "",
        f"{common.HINT}Up/Down select · Enter activate · "
        f"Left/Esc {close_action}{common.RST}",
    ])
    return lines


def activate_menu_item(item, backend_name):
    """Apply an item and return a switch, quit, or menu navigation signal."""
    if item == "vllm":
        return "model_menu"
    if item in VLLM_MODELS:
        return SwitchRequest("vllm", item)
    if item == "ollama":
        if item != backend_name:
            return SwitchRequest(item)
        return "close"
    if item == "graph":
        return "graph_menu"
    if item == "back":
        return "main_menu"
    if item == "graph_width_down":
        common.display.change_width(-1)
    elif item == "graph_width_up":
        common.display.change_width(1)
    elif item == "graph_height_down":
        common.display.change_height(-1)
    elif item == "graph_height_up":
        common.display.change_height(1)
    elif item == "graph_toggle":
        common.display.toggle_graph()
    elif item == "quit":
        return "quit"
    return None


def stdout_isatty():
    """Return whether stdout is a terminal, even for closed streams."""
    try:
        return sys.stdout.isatty()
    except (OSError, ValueError):
        return False


def confirm_switch(name):
    """Ask before stopping the current backend; default to cancellation."""
    try:
        answer = input(
            f"Switch to {name}? The other server will be stopped. [y/N] "
        )
    except (EOFError, KeyboardInterrupt, OSError):
        return False
    return answer.strip().lower() in ("y", "yes")


def switch_backend(name, model=None):
    """Run the existing backend switch script and wait for its result."""
    script = os.path.join(SWITCH_DIR, SWITCH_SCRIPTS[name])
    if not os.path.isfile(script) or not os.access(script, os.X_OK):
        raise RuntimeError(f"Switch script is not executable: {script}")
    print(f"Selecting {VLLM_MODELS.get(model, name)} …", flush=True)
    try:
        result = subprocess.run([script, model] if model else [script], check=False)
    except OSError as error:
        raise RuntimeError(f"Could not start switch script: {error}") from error
    if result.returncode:
        raise RuntimeError(
            f"Switch to {name} failed (exit {result.returncode})."
        )
    return 0


def vllm_reachable(url):
    """Check whether the vLLM metrics endpoint is reachable."""
    headers = {}
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url.rstrip("/") + "/metrics", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=0.7) as response:
            return 200 <= response.status < 400
    except Exception:
        return False


def ollama_reachable():
    """Detect Ollama through its API or running llama-server processes."""
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=0.7):
            return True
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["pgrep", "-a", "llama-server"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_backend(url):
    """Detect a unique backend without guessing when detection is ambiguous."""
    vllm_found = vllm_reachable(url)
    ollama_found = ollama_reachable()
    if vllm_found and ollama_found:
        raise RuntimeError(
            "Ollama and vLLM are both reachable. Please specify --backend ollama "
            "or --backend vllm."
        )
    if vllm_found:
        return "vllm"
    if ollama_found:
        return "ollama"
    raise RuntimeError(
        "No reachable Ollama or vLLM backend found. "
        "Select a backend explicitly with --backend ollama or --backend vllm."
    )


def make_backend(name, url):
    if name == "ollama":
        return ollama.OllamaBackend()
    if name == "vllm":
        return vllm.VllmBackend(url)
    raise ValueError(f"unknown backend: {name}")


def run(backend, once=False, interactive=None, notice=None):
    """Run one backend lifecycle with keyboard controls.

    A switch key ends only the current backend view and returns a SwitchRequest.
    The calling monitor then runs the switch script after the terminal and
    backend lifecycle have been cleaned up.
    """
    if interactive is None:
        try:
            interactive = not once and sys.stdin.isatty()
        except (OSError, ValueError):
            interactive = False
    backend.notice = notice
    terminal = TerminalInput() if interactive else None
    plain = once or not interactive or not stdout_isatty()
    menu_open = False
    submenu = None
    menu_selected = 0
    try:
        if terminal is not None:
            terminal.__enter__()
        try:
            backend.start()
        except Exception as error:
            print(f"llm-top: {error}", file=sys.stderr)
            return 1

        if not plain:
            sys.stdout.write("\033[?25l\033[2J")
        while True:
            backend.poll()
            models = getattr(getattr(backend, "monitor", None), "models", None)
            active = models[0] if isinstance(models, list) and models else None
            if menu_open:
                lines = menu_lines(
                    backend.name, menu_selected, graph_menu=submenu == "graph_menu",
                    model_menu=submenu == "model_menu", active=active,
                )
                endpoint = (vllm.api_line(backend.monitor) if backend.name == "vllm"
                            else common.api_line("Ollama", 11434))
                lines.insert(1, endpoint)
                common.write_frame(lines, plain=plain)
            else:
                backend.render(plain=plain)
            if once:
                return 1 if backend.failed else 0
            key = read_key(POLL_INTERVAL) if interactive else None
            if not interactive:
                time.sleep(POLL_INTERVAL)
            action = key_action(key)
            if not menu_open:
                if action == "left":
                    menu_open = True
                    menu_selected = 0 if backend.name == "ollama" else 1
                continue
            items = MENUS[submenu]
            if action in ("left", "escape"):
                if submenu:
                    menu_selected = PARENT_INDEX[submenu]
                    submenu = None
                else:
                    menu_open = False
            elif action == "up":
                menu_selected = (menu_selected - 1) % len(items)
            elif action == "down":
                menu_selected = (menu_selected + 1) % len(items)
            elif action == "enter":
                item = items[menu_selected][0]
                result = activate_menu_item(item, backend.name)
                if isinstance(result, SwitchRequest):
                    return result
                if result == "quit":
                    return 0
                if result == "close":
                    menu_open = False
                    submenu = None
                elif result in PARENT_INDEX:
                    submenu = result
                    menu_selected = (list(VLLM_MODELS).index(active)
                                     if submenu == "model_menu" and active in VLLM_MODELS
                                     else 0)
                elif result == "main_menu":
                    menu_selected = PARENT_INDEX[submenu]
                    submenu = None
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        sys.stdout.write(f"\nllm-top: {error}\n")
        return 1
    finally:
        try:
            try:
                backend.close()
            except Exception:
                # Terminal cleanup is more important than a cleanup error.
                pass
        finally:
            if terminal is not None:
                terminal.close()
            if not plain:
                sys.stdout.write("\033[?25h\n")
            sys.stdout.flush()


def run_monitor(name, url, once=False):
    """Keep the monitor running and perform requested backend switches."""
    notice = None
    while True:
        backend = make_backend(name, url)
        result = run(backend, once=once, notice=notice)
        if not isinstance(result, SwitchRequest):
            return result

        # The switch script needs a normal terminal for sudo and its own status
        # messages. run() has already restored the keyboard.
        if stdout_isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
        try:
            label = VLLM_MODELS.get(result.model, result.target)
            if not confirm_switch(label):
                notice = f"Switch to {label} cancelled"
                continue
            if result.model:
                switch_backend(result.target, result.model)
            else:
                switch_backend(result.target)
        except RuntimeError as error:
            # Keep the current view and make the error visible.
            notice = f"Switch to {label} failed: {error}"
        else:
            name = result.target
            notice = f"Backend {name} active"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Terminal monitor for Ollama and vLLM",
        usage=(
            "llm-top [--backend {auto,ollama,vllm}] [--url URL] [--once]\n"
            "       llm-top switch {ollama,vllm} [--model ID]\n"
            "       llm-top --switch {ollama,vllm}"
        ),
        epilog="""Examples:
  llm-top
  llm-top --backend ollama
  llm-top --backend vllm --url http://127.0.0.1:8000 --once
  llm-top switch ollama
  llm-top --switch vllm

Keys in the monitor:
  Left arrow   open/close the menu
  Up / Down    navigate the menu
  Enter        select a menu item
  Ctrl+C       quit

Environment variables:
  LLM_TOP_BACKEND  auto, ollama, or vllm
  VLLM_URL         Default vLLM API URL
  VLLM_API_KEY     Bearer token for vLLM requests
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "action", nargs="?", choices=("switch",),
        help="Switch backends",
    )
    parser.add_argument(
        "target", nargs="?", choices=("ollama", "vllm"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--switch", dest="switch_option", choices=("ollama", "vllm"),
        metavar="BACKEND", help="Switch backend (alias for switch BACKEND)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "ollama", "vllm"),
        default=os.environ.get("LLM_TOP_BACKEND", "auto"),
        help="Select a backend or detect it automatically (default: auto)",
    )
    parser.add_argument(
        "--url",
        default=vllm.DEFAULT_URL,
        help="vLLM API base URL (default: VLLM_URL or localhost:8000)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Query once, display plain text, and exit",
    )
    parser.add_argument("--model", choices=VLLM_MODELS, help="Serve only this vLLM model")
    args = parser.parse_args(argv)
    target = args.switch_option
    if args.action == "switch":
        if target is not None or args.target is None:
            parser.error("switch requires exactly one target: ollama or vllm")
        target = args.target
    elif args.target is not None:
        parser.error("A target is only allowed with the switch command.")
    if args.model and target != "vllm":
        parser.error("--model requires switch vllm")
    if target is not None:
        if args.once:
            parser.error("--once cannot be used with a backend switch.")
        try:
            return switch_backend(target, args.model)
        except RuntimeError as error:
            parser.exit(1, f"llm-top: {error}\n")
    try:
        name = detect_backend(args.url) if args.backend == "auto" else args.backend
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"llm-top: {error}\n")
    return run_monitor(name, args.url, once=args.once)


if __name__ == "__main__":
    sys.exit(main())
