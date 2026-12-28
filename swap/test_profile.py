"""Integration check with an isolated, CPU-only llama-swap instance."""
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
import yaml
import drain


SWAP_DIR = Path(__file__).resolve().parent


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "test.yaml"
    models = yaml.safe_load((SWAP_DIR / "config.yaml").read_text())["models"]
    for model in models:
        subprocess.run(["python3", str(SWAP_DIR / "profile.py"), model, path],
                       check=True)
        config = yaml.safe_load(path.read_text())
        assert list(config["models"]) == [model]
        assert config["models"][model].get("concurrencyLimit") == 64, model
        assert config["hooks"]["on_startup"]["preload"] == [model]
    frontend, backend = port(), port()
    base = f"http://127.0.0.1:{frontend}"
    config["models"][model] = {
        "cmd": f"python3 -m http.server {backend} --bind 127.0.0.1 --directory {directory}",
        "proxy": f"http://127.0.0.1:{backend}",
        "checkEndpoint": "/",
    }
    path.write_text(yaml.safe_dump(config))
    proc = subprocess.Popen([str(SWAP_DIR / "llama-swap"), "-config", path,
                             "-listen", base[7:]],
                            stdout=subprocess.DEVNULL)
    try:
        for i in range(50):
            time.sleep(.2)
            try:
                if json.load(urlopen(base+"/running"))["running"][0]["state"]=="ready":
                    break
            except (OSError, IndexError):
                pass
        else:
            raise RuntimeError("preload failed")
        drain.pause(base)
        assert not json.load(urlopen(base+"/running"))["running"]
        print("preload and pause OK")
    finally:
        proc.terminate()
        proc.wait(timeout=15)
