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
    "LLM_TOP_SWITCH_DIR", os.path.dirname(os.path.realpath(__file__)))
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
    ("kv", "vLLM KV cache  →"),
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
PROJECT_DIR = os.path.dirname(os.path.realpath(__file__))
CATALOG = os.path.expanduser(os.environ.get(
    "LLM_TOP_VLLM_CATALOG", os.path.join(PROJECT_DIR, "swap", "config.yaml")))
MENUS = {None: MENU_ITEMS, "graph_menu": GRAPH_MENU_ITEMS}
BACKEND_LABELS = {"ollama": "Ollama", "vllm": "vLLM"}
VLLM_MODELS = {}
catalog_error = ""


def refresh_models():
    """Keep the CLI and the menu in sync with the launcher's full catalog."""
    global catalog_error
    try:
        import yaml
        with open(CATALOG, encoding="utf-8") as stream:
            profiles = yaml.safe_load(stream)["models"]
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError
        models = {}
        for key, profile in profiles.items():
            if not isinstance(key, str) or not key or not isinstance(profile, dict):
                raise ValueError
            label = profile.get("name") or key
            if not isinstance(label, str) or not label.isprintable():
                raise ValueError
            models[key] = label
    except ImportError:
        catalog_error = "Install PyYAML to read the vLLM catalog."
        models = {}
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        catalog_error = f"Cannot read models from {CATALOG}"
        models = {}
    else:
        catalog_error = ""
    VLLM_MODELS.clear()
    VLLM_MODELS.update(models)
    MENUS["model_menu"] = (*models.items(), (None, "Back"))


refresh_models()
PARENT_INDEX = {"graph_menu": GRAPH_SETTINGS_INDEX, "model_menu": 1}


class SwitchRequest:
    """Internal signal requesting a switch to another backend."""

    def __init__(self, target, model=None, force=False):
        self.model = model
        self.target = target
        self.force = force


def switch_label(request):
    """Display name of the target of a confirmed switch request."""
    if request.model:
        return VLLM_MODELS.get(request.model, request.model)
    return BACKEND_LABELS.get(request.target, request.target)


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


def menu_items(backend_name, submenu=None):
    if submenu is None and backend_name == "vllm":
        return (*MENU_ITEMS[:-2], ("test_prompt", "Test prompt"), *MENU_ITEMS[-2:])
    return MENUS[submenu]


def prompt_dialog(monitor, terminal, plain):
    """Temporarily restore line editing and keep the result until Enter."""
    terminal.close()
    try:
        if not plain:
            sys.stdout.write("\033[?25h")
        model = monitor.models[0] if monitor.models else None
        common.write_frame(["vLLM · Test prompt", f"Model: {model or '-'}", ""],
                           plain=plain)
        if monitor.swap_status or not model or model == "?":
            print(monitor.swap_status or "No model available")
        else:
            prompt = input("Prompt (empty to cancel): ").strip()
            if not prompt:
                return
            visible_prompt = "".join(c for c in prompt if c.isprintable())
            common.write_frame(["vLLM · Test prompt", f"Model: {model}", "",
                                f"Prompt: {visible_prompt}", "", "Answer (Ctrl+C to cancel):"],
                               plain=plain)

            def show_chunk(chunk):
                text = "".join(c for c in chunk if c.isprintable() or c in "\n\t")
                print(text, end="", flush=True)

            start = time.monotonic()
            try:
                result = monitor.test_prompt(model, prompt, show_chunk)
                elapsed = time.monotonic() - start
                tokens = result.tokens
                rate = (f"{tokens / elapsed:.2f}" if tokens is not None and elapsed > 0
                        else "n/a")
                count = tokens if tokens is not None else "n/a"
                print(f"\n\n{count} output tokens · {elapsed:.2f} s · {rate} t/s (end-to-end)")
                if result.finish == "length":
                    print("Token limit reached. Try a shorter prompt or request a shorter reply.")
                elif not result.answer:
                    print(f"No visible reply (finish reason: {result.finish or 'unknown'}).")
                elif result.finish not in (None, "stop"):
                    print(f"Finish reason: {result.finish}")
            except (OSError, ValueError) as error:
                print(f"\nTest failed: {error}")
        input("\nEnter to return to menu ")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        terminal.__enter__()
        if not plain:
            sys.stdout.write("\033[?25l\033[2J")


def menu_lines(backend_name, selected, graph_menu=False, model_menu=False,
               active=None, samples=None):
    """Build the main menu or a submenu."""
    settings = common.display
    visibility = "visible" if settings.graph_visible else "hidden"
    if model_menu:
        items = MENUS["model_menu"]
        title = "Switch to vLLM"
        hint = catalog_error
        if not catalog_error:
            import llm_top_kv
            used, total = common.ram()
            hint = f"System RAM now {used:.1f} / {total:.1f} GiB"
            if backend_name == "vllm" and isinstance(samples, dict):
                usage = vllm.metric_sum(samples, "vllm:kv_cache_usage_perc")
                if usage is not None:
                    hint += f" · Active KV {usage:.1%} used"
    else:
        items = GRAPH_MENU_ITEMS if graph_menu else menu_items(backend_name)
        title = "Graph settings" if graph_menu else "Menu"
        hint = f"Graph {settings.graph_width} × {settings.graph_height} · {visibility}"
    lines = [f"{common.BOLD}{title}{common.RST}", f"{common.DIM}{hint}{common.RST}", ""]
    if model_menu and not catalog_error:
        lines.extend(["Next load · RAM~ = weight files + KV, excluding runtime overhead",
                      f"  {'Model':<34} {llm_top_kv.MEMORY_HEADER}"])
    for index, (action, label) in enumerate(items):
        if action == "graph_toggle":
            label = "Show graph" if not settings.graph_visible else "Hide graph"
        if action is not None and action == (active if model_menu else backend_name):
            label += " (active)"
        if model_menu and action is not None and not catalog_error:
            label = f"{label[:34]:<34} {llm_top_kv.memory_columns(action)}"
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


def menu_endpoint(backend):
    """Endpoint line shown above the menu and the switch confirmation."""
    return (vllm.api_line(backend.monitor) if backend.name == "vllm"
            else common.api_line("Ollama", 11434))


def confirm_lines(label, note=None, force=False):
    """Build a normal or explicitly confirmed force switch overlay."""
    if force:
        title = f"Force switch to {label}?"
        warning = "Running and queued requests will be cancelled."
        hint = "Enter/y confirm force · Left/Esc cancel"
    else:
        title = f"Switch to {label}?"
        warning = None
        hint = "Enter confirm · f force · Left/Esc go back"
    lines = [f"{common.BOLD}{title}{common.RST}", ""]
    if note:
        lines.append(f"{common.BOLD}{note}{common.RST}")
        lines.append("")
    if warning:
        lines.append(f"{common.BOLD}{warning}{common.RST}")
        lines.append("")
    lines.append(f"{common.BOLD}{hint}{common.RST}")
    return lines


def bold_line(line):
    """Make a possibly styled line bold without losing its colors."""
    return (f"{common.BOLD}"
            f"{line.replace(common.RST, common.RST + common.BOLD)}"
            f"{common.RST}")


def activate_menu_item(item, backend_name):
    """Apply an item and return a switch, quit, or menu navigation signal."""
    if item == "vllm":
        refresh_models()
        return "model_menu"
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


def switch_backend(name, model=None, *, force=False):
    """Run the existing backend switch script and wait for its result."""
    script = os.path.join(SWITCH_DIR, SWITCH_SCRIPTS[name])
    if not os.path.isfile(script) or not os.access(script, os.X_OK):
        raise RuntimeError(f"Switch script is not executable: {script}")
    print(f"Selecting {VLLM_MODELS.get(model, name)} …", flush=True)
    command = [script, model] if model else [script]
    if force:
        command.append("--force")
    try:
        result = subprocess.run(command, check=False)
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

    A switch key opens a confirmation overlay: Enter confirms a normal switch,
    while f opens a separate force confirmation. Left/Esc returns to the menu.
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
    confirm_request = None
    confirm_force = False
    cache_menu = None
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
            if confirm_request is not None:
                note = ("Only the selected model will be available via the API."
                        if confirm_request.model else None)
                lines = confirm_lines(
                    switch_label(confirm_request), note, force=confirm_force
                )
                lines.insert(1, bold_line(menu_endpoint(backend)))
                common.write_frame(lines, plain=plain)
            elif cache_menu is not None:
                common.write_frame(cache_menu.lines(), plain=plain)
            elif menu_open:
                lines = menu_lines(
                    backend.name, menu_selected, graph_menu=submenu == "graph_menu",
                    model_menu=submenu == "model_menu", active=active,
                    samples=getattr(getattr(backend, "monitor", None), "samples", None),
                )
                lines.insert(1, menu_endpoint(backend))
                common.write_frame(lines, plain=plain)
            else:
                backend.render(plain=plain)
            if once:
                return 1 if backend.failed else 0
            key = read_key(POLL_INTERVAL) if interactive else None
            if not interactive:
                time.sleep(POLL_INTERVAL)
            action = key_action(key)
            if cache_menu is not None:
                if cache_menu.handle(action, key):
                    cache_menu = None
                continue
            if confirm_request is not None:
                if confirm_force:
                    if action == "enter" or key in ("y", "Y"):
                        confirm_request.force = True
                        return confirm_request
                    if action in ("left", "escape"):
                        confirm_request = None
                        confirm_force = False
                else:
                    if action == "enter":
                        return confirm_request
                    if key in ("f", "F"):
                        confirm_force = True
                    elif action in ("left", "escape"):
                        confirm_request = None
                continue
            if not menu_open:
                if action == "left":
                    menu_open = True
                    menu_selected = 0 if backend.name == "ollama" else 1
                continue
            items = menu_items(backend.name, submenu)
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
                if submenu == "model_menu" and item is not None:
                    confirm_request = SwitchRequest("vllm", item)
                    continue
                if submenu is None and item == "kv":
                    refresh_models()
                    if catalog_error:
                        submenu, menu_selected = "model_menu", 0
                    else:
                        from llm_top_kv_menu import CacheMenu
                        cache_menu = CacheMenu(VLLM_MODELS, active)
                    continue
                if item == "test_prompt":
                    prompt_dialog(backend.monitor, terminal, plain)
                    continue
                result = activate_menu_item(item if item is not None else "back", backend.name)
                if isinstance(result, SwitchRequest):
                    confirm_request = result
                    continue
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
            try:
                # The vLLM view uses a child process for Ollama history. Stop
                # it before a backend switch or process exit can start another
                # writer to the same state file.
                ollama.close_history_collector()
            except Exception:
                pass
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
        # messages. run() has already restored the keyboard and confirmed the
        # requested normal or force switch.
        if stdout_isatty():
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.flush()
        try:
            options = {"force": True} if getattr(result, "force", False) else {}
            if result.model:
                switch_backend(result.target, result.model, **options)
            else:
                switch_backend(result.target, **options)
        except RuntimeError as error:
            # Keep the current view and make the error visible.
            notice = f"Switch to {switch_label(result)} failed: {error}"
        else:
            name = result.target
            notice = f"Backend {name} active"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Terminal monitor for Ollama and vLLM",
        usage=(
            "llm-top [--backend {auto,ollama,vllm}] [--url URL] [--once]\n"
            "       llm-top switch {ollama,vllm} [--model ID] [--force]\n"
            "       llm-top --switch {ollama,vllm} [--force]"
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
  Enter        select a menu item, confirm a normal switch
  f            choose force in a switch confirmation (then Enter or y)
  Ctrl+C       quit

Environment variables:
  LLM_TOP_BACKEND  auto, ollama, or vllm
  VLLM_URL         Default vLLM API URL
  VLLM_API_KEY     Bearer token for vLLM requests
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "action", nargs="?", choices=("switch", "kv"),
        help="Switch backends or preview vLLM KV budgets",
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
    parser.add_argument("--model", choices=VLLM_MODELS, help="Select a vLLM model")
    parser.add_argument("--force", action="store_true",
                        help="Cancel running and queued requests when switching")
    parser.add_argument("--context", type=int, help="Preview context tokens with kv")
    parser.add_argument("--parallel", type=int, help="Preview concurrent requests with kv")
    args = parser.parse_args(argv)
    if args.action == "kv":
        if args.target or args.switch_option or args.force or args.once:
            parser.error("kv only previews cache budgets")
        if not VLLM_MODELS:
            parser.error(catalog_error or "No vLLM models")
        import llm_top_kv
        return llm_top_kv.report([args.model] if args.model else VLLM_MODELS,
                                 args.context, args.parallel)
    if args.context is not None or args.parallel is not None:
        parser.error("--context and --parallel require kv")
    target = args.switch_option
    if args.action == "switch":
        if target is not None or args.target is None:
            parser.error("switch requires exactly one target: ollama or vllm")
        target = args.target
    elif args.target is not None:
        parser.error("A target is only allowed with the switch command.")
    if args.force and target is None:
        parser.error("--force requires a switch target")
    if args.model and target != "vllm":
        parser.error("--model requires switch vllm")
    if target is not None:
        if args.once:
            parser.error("--once cannot be used with a backend switch.")
        try:
            return switch_backend(target, args.model, force=args.force)
        except RuntimeError as error:
            parser.exit(1, f"llm-top: {error}\n")
    try:
        name = detect_backend(args.url) if args.backend == "auto" else args.backend
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"llm-top: {error}\n")
    return run_monitor(name, args.url, once=args.once)


if __name__ == "__main__":
    sys.exit(main())
