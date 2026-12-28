"""Generate a single-model llama-swap configuration from the local catalog."""
import sys
from pathlib import Path
import yaml

SWAP_DIR = Path(__file__).resolve().parent
catalog = yaml.safe_load((SWAP_DIR / "config.yaml").read_text())
target = sys.argv[1]
if not target and (SWAP_DIR / "active.yaml").is_file():
    active = yaml.safe_load((SWAP_DIR / "active.yaml").read_text())
    target, = active["models"]
target = target or "nemochonk-nano"
if target not in catalog["models"]:
    sys.exit("Unbekanntes Modell: " + target)
catalog["models"] = {target: catalog["models"][target]}
catalog["hooks"] = {"on_startup": {"preload": [target]}}
Path(sys.argv[2]).write_text(yaml.safe_dump(catalog, sort_keys=False))
print(target)
