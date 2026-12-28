#!/bin/bash
set -euo pipefail
MANAGEMENT_DIR=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
DATA_DIR=${LLM_TOP_VLLM_DATA:-$HOME/vllm}
cd "$DATA_DIR"
DATA_DIR=$PWD
exec >>"$DATA_DIR/setup.log" 2>&1
date
source "$MANAGEMENT_DIR/mistral5/scripts/common.sh"
wait_for_job() {
  while [[ -d /proc/$1 ]] && [[ $(stat -c %Z /proc/"$1") == "$2" ]]; do sleep 10; done
}
install_engine() {
  wait_for_job 3734049 "$1"
  if ! grep -qs INSTALL_DONE install.log; then
    if ! git -C "$NEMO_HOME/src" rev-parse --verify HEAD >/dev/null 2>&1; then
      git -C "$NEMO_HOME/src" fetch --depth 1 origin "$FORK_COMMIT"
      git -C "$NEMO_HOME/src" checkout "$FORK_COMMIT"
    fi
    bash "$MANAGEMENT_DIR/mistral5/scripts/install.sh" >"$DATA_DIR/install.log" 2>&1
  fi
  grep INSTALL_DONE install.log
}
install_engine "$1" &
engine=$!
wait_for_job 3733900 "$2"
echo 'Prüfe Download'
python3 - "$MODEL_DIR" <<'PY'
import sys,json,pathlib,subprocess
for item in json.load(open("files.json")):
    f=pathlib.Path(sys.argv[1])/item['path']
    if f.name.startswith('.'):continue
    if not f.exists() or f.stat().st_size!=item['size']:
        subprocess.run(['curl','-fsSL','--retry','8','-C','-','-o',str(f),'https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/'+f.name],check=True)
    assert f.stat().st_size==item['size']
PY
(cd "$MODEL_DIR"; sha256sum -c "$RECIPE_DIR/scripts/weights.sha256")
wait "$engine"
touch "$DATA_DIR/verified"
echo 'Installation abgeschlossen'
"$MANAGEMENT_DIR/mistral-start.sh" auto
curl -fsS --max-time 180 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Antworte nur mit OK."}],"max_tokens":512}' | python3 -c 'import json,sys; c=json.load(sys.stdin)["choices"][0]["message"]["content"]; assert c; print("API-Test:",c)'
mkdir -p "$DATA_DIR/test"
cd "$DATA_DIR/test"
timeout 180 "$HOME/.opencode/bin/opencode" run --standalone -m gb10/nemochonk-nano 'Antworte nur mit OK. Keine Werkzeuge verwenden.'
echo 'Tests beendet'
