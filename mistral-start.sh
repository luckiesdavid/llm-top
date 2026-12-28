#!/bin/bash
set -euo pipefail
MANAGEMENT_DIR=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
DATA_DIR=${LLM_TOP_VLLM_DATA:-$HOME/vllm}
ollama_idle(){
  curl -fsS --max-time 4 http://127.0.0.1:11434/metrics |
    awk '
      /^ollama_requests_running[{ ]/{seen_running=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      /^ollama_requests_waiting[{ ]/{seen_waiting=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      END{exit !(seen_running && seen_waiting && !invalid && busy==0)}
    ' || { echo 'Ollama-Anfragen aktiv oder Status unbekannt. Wechsel abgebrochen.'; exit 1; }
}
vllm_idle(){
  curl -fsS --max-time 4 http://127.0.0.1:8000/metrics |
    awk '
      /^vllm:num_requests_running[{ ]/{seen_running=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      /^vllm:num_requests_waiting[{ ]/{seen_waiting=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      END{exit !(seen_running && seen_waiting && !invalid && busy==0)}
    ' || { echo 'vLLM-Anfragen aktiv oder Status unbekannt. Wechsel abgebrochen.'; exit 1; }
}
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
  echo "Mistral-Container läuft bereits. Status: $MANAGEMENT_DIR/mistral-status.sh"
  exit 0
fi
if ss -Hltn 'sport = :8000' | grep -q .; then echo 'Port 8000 belegt'; exit 2; fi
if grep -qx vllm <<< "$running"; then vllm_idle; fi
# Both source backends are checked before Ollama or any container is changed.
source "$MANAGEMENT_DIR/pause-ollama.sh" 105
if grep -qx vllm <<< "$running"; then docker stop vllm; fi
export VARIANT=E MAXLEN="$kv_context" MAXSEQS="$kv_parallel" PORT=8000 MTP=1
bash "$MANAGEMENT_DIR/mistral5/scripts/start.sh" --kv-cache-memory-bytes "$kv_bytes"
