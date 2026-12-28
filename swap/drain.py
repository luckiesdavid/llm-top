"""Refuse busy switches, then block new inference before stopping llama-swap."""
import json
import sys
import time
from urllib.request import urlopen


def check_idle(base):
    deadline = time.monotonic() + 5
    with urlopen(base + "/api/events", timeout=5) as stream:
        for line in stream:
            if time.monotonic() >= deadline:
                break
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if event["type"] != "inflight":
                continue
            data = json.loads(event["data"])
            if data["operation"] == "snapshot":
                if data.get("requests", []) != []:
                    raise RuntimeError("Anfragen aktiv oder vorgemerkt")
                return
    raise RuntimeError("Anfragestatus unbekannt")


def pause(base):
    check_idle(base)
    try:
        with urlopen(base + "/api/models/pause", data=b"", timeout=150) as response:
            response.read()
        check_idle(base)
    except Exception:
        with urlopen(base + "/api/models/resume", data=b"", timeout=5):
            pass
        raise


if __name__ == "__main__":
    try:
        pause("http://127.0.0.1:8000")
    except Exception as error:
        sys.exit(f"Wechsel abgebrochen. {error}")
