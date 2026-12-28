#!/bin/bash
DATA_DIR=${LLM_TOP_VLLM_DATA:-$HOME/vllm}
cd "$DATA_DIR" || exit 1
systemctl --user is-active --quiet mistral5-setup && echo "Installation oder Test läuft"
python3 - <<'PY'
import json,pathlib
root=pathlib.Path.home()/'models/NemoChonk-Nano-95B-A7B-Preview'
files=json.load(open('files.json'))
done=sum(x.stat().st_size for x in root.glob('*') if x.is_file())
size=sum(x['size'] for x in files if not x['path'].startswith('.'))
print(f'Modelldownload {done/1e9:.2f} / {size/1e9:.2f} GB ({done/size:.1%})')
PY
tail -n 2 pull.log install.log setup.log "$HOME/nemochonk/logs/serve_latest.log" 2>/dev/null
curl -fsS --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null | python3 -c 'import json,sys; print("API bereit:", [m["id"] for m in json.load(sys.stdin)["data"]])' 2>/dev/null || echo "API auf Port 8000 noch nicht bereit"
