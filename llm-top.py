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

import llm_top_ollama as ollama
import llm_top_vllm as vllm


POLL_INTERVAL = 0.5
OLLAMA_URL = "http://127.0.0.1:11434"
SWITCH_DIR = os.environ.get(
    "LLM_TOP_SWITCH_DIR", os.path.expanduser("~/projects/vllm"))
SWITCH_SCRIPTS = {"ollama": "run_ollama", "vllm": "run_vllm"}
SWITCH_KEYS = {"\x0f": "ollama", "\x16": "vllm"}  # Ctrl+O, Ctrl+V
QUIT_KEYS = {"q", "Q"}


class SwitchRequest:
    """Internal signal requesting a switch to another backend."""

    def __init__(self, target):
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
            # Do not treat Ctrl+O and Ctrl+V as terminal special functions.
            attrs = termios.tcgetattr(self.fd)
            attrs[0] &= ~(termios.IXON | getattr(termios, "IEXTEN", 0))
            termios.tcsetattr(self.fd, termios.TCSADRAIN, attrs)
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
    """Read one key without blocking; None means no input."""
    try:
        if not sys.stdin.isatty():
            if timeout:
                time.sleep(timeout)
            return None
        fd = sys.stdin.fileno()
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            return None
        return os.read(fd, 1).decode("ascii", "ignore") or None
    except (OSError, ValueError):
        if timeout:
            time.sleep(timeout)
        return None


def key_action(key):
    """Only Ctrl+O/Ctrl+V switch backends; Q quits the monitor."""
    if key in QUIT_KEYS:
        return "quit"
    return SWITCH_KEYS.get(key)


def stdout_isatty():
    """Return whether stdout is a terminal, even for closed streams."""
    try:
        return sys.stdout.isatty()
    except (OSError, ValueError):
        return False


def switch_backend(name):
    """Run the existing backend switch script and wait for its result."""
    script = os.path.join(SWITCH_DIR, SWITCH_SCRIPTS[name])
    if not os.path.isfile(script) or not os.access(script, os.X_OK):
        raise RuntimeError(f"Switch script is not executable: {script}")
    print(
        f"Switching to {name}: the other server will be stopped. "
        "The script waits for readiness."
    )
    try:
        result = subprocess.run([script], check=False)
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
            backend.render(plain=plain)
            if once:
                return 1 if backend.failed else 0
            key = read_key(POLL_INTERVAL) if interactive else None
            if not interactive:
                time.sleep(POLL_INTERVAL)
            action = key_action(key)
            if action == "quit":
                return 0
            if action and action != backend.name:
                return SwitchRequest(action)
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
            switch_backend(result.target)
        except RuntimeError as error:
            # Keep the current view and make the error visible.
            notice = f"Switch to {result.target} failed: {error}"
        else:
            name = result.target
            notice = f"Backend {name} active"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Terminal monitor for Ollama and vLLM",
        usage=(
            "llm-top [--backend {auto,ollama,vllm}] [--url URL] [--once]\n"
            "       llm-top switch {ollama,vllm}\n"
            "       llm-top --switch {ollama,vllm}"
        ),
        epilog="""Examples:
  llm-top
  llm-top --backend ollama
  llm-top --backend vllm --url http://127.0.0.1:8000 --once
  llm-top switch ollama
  llm-top --switch vllm

Keys in the monitor:
  Ctrl+O       switch to Ollama
  Ctrl+V       switch to vLLM
  Q / Ctrl+C   quit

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
    args = parser.parse_args(argv)
    target = args.switch_option
    if args.action == "switch":
        if target is not None or args.target is None:
            parser.error("switch requires exactly one target: ollama or vllm")
        target = args.target
    elif args.target is not None:
        parser.error("A target is only allowed with the switch command.")
    if target is not None:
        if args.once:
            parser.error("--once cannot be used with a backend switch.")
        try:
            return switch_backend(target)
        except RuntimeError as error:
            parser.exit(1, f"llm-top: {error}\n")
    try:
        name = detect_backend(args.url) if args.backend == "auto" else args.backend
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"llm-top: {error}\n")
    return run_monitor(name, args.url, once=args.once)


if __name__ == "__main__":
    sys.exit(main())
