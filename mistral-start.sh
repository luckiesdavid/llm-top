#!/bin/bash
set -euo pipefail
MANAGEMENT_DIR=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
DATA_DIR=${LLM_TOP_VLLM_DATA:-$HOME/vllm}
if systemctl --user is-active --quiet pgx-swap; then echo "Modellwahl aktiv. Erst run_ollama ausführen."; exit 1; fi
cd "$DATA_DIR"
source "$MANAGEMENT_DIR/kv-cache.sh"
pgx_kv_plan "nemochonk-nano"
exec 9>"$MANAGEMENT_DIR/.wechsel.lock"
flock -n 9 || { echo "Modellwechsel läuft bereits."; exit 1; }
if [[ ${1:-} == auto ]]; then echo "Bitte Mistral manuell starten."; exit 2; fi
if [[ ! -f "$DATA_DIR/verified" || ! -x "$HOME/nemochonk/venv/bin/vllm" ]]; then echo "Installation läuft oder unvollständig. Siehe $DATA_DIR/setup.log"; exit 1; fi
running=$(docker ps --format '{{.Names}}')
if grep -qx nemochonk <<< "$running"; then
  sudo systemctl stop ollama
  echo "Mistral-Container läuft bereits. Status: $MANAGEMENT_DIR/mistral-status.sh"
  exit 0
fi
if grep -qx vllm <<< "$running"; then docker stop vllm; fi
if ss -Hltn 'sport = :8000' | grep -q .; then echo 'Port 8000 belegt'; exit 2; fi
source "$MANAGEMENT_DIR/pause-ollama.sh" 105
export VARIANT=E MAXLEN="$kv_context" MAXSEQS="$kv_parallel" PORT=8000 MTP=1
bash "$MANAGEMENT_DIR/mistral5/scripts/start.sh" --kv-cache-memory-bytes "$kv_bytes"
