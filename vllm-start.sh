#!/usr/bin/env bash
# Startet vLLM mit einem lokal gecachten Modell (OpenAI-API auf http://127.0.0.1:8000/v1)
# Aufruf: ~/projects/llm-top/vllm-start.sh [27b|0.5b|mistral5|ollama]
# Zurück: ~/projects/llm-top/run_ollama
set -eo pipefail
MANAGEMENT_DIR=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
DATA_DIR=${LLM_TOP_VLLM_DATA:-$HOME/vllm}
case "${0##*/}" in
  run_vllm) exec "$MANAGEMENT_DIR/swap/switch" start "$@" ;;
  run_ollama) exec "$MANAGEMENT_DIR/swap/switch" ollama "$@" ;;
esac
if systemctl --user is-active --quiet pgx-swap; then echo "Modellwahl aktiv. Erst run_ollama ausführen."; exit 1; fi
if [[ ${1:-} == mistral5 ]]; then exec "$MANAGEMENT_DIR/mistral-start.sh"; fi
exec 9>"$MANAGEMENT_DIR/.wechsel.lock"
flock -n 9 || { echo "Modellwechsel läuft bereits."; exit 1; }
ollama_idle(){
  curl -fsS --max-time 4 http://127.0.0.1:11434/metrics |
    awk '
      /^ollama_requests_running[{ ]/{seen_running=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      /^ollama_requests_waiting[{ ]/{seen_waiting=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      END{exit !(seen_running && seen_waiting && !invalid && busy==0)}
    ' || { echo 'Ollama-Anfragen aktiv oder Status unbekannt. Wechsel abgebrochen.'; exit 1; }
}
vllm_idle(){
  curl -fsS --max-time 4 http://127.0.0.1:${1:-8000}/metrics |
    awk '
      /^vllm:num_requests_running[{ ]/{seen_running=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      /^vllm:num_requests_waiting[{ ]/{seen_waiting=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      END{exit !(seen_running && seen_waiting && !invalid && busy==0)}
    ' || { echo 'vLLM-Anfragen aktiv oder Status unbekannt. Wechsel abgebrochen.'; exit 1; }
}
case "${1:-27b}" in
  ollama)
    running=$(docker ps --format '{{.Names}}')
    # No container is stopped until both source backends have a known idle
    # request status. Missing metrics are deliberately fatal.
    if systemctl is-active --quiet ollama; then ollama_idle; fi
    for name in nemochonk vllm; do
      if grep -qx "$name" <<< "$running"; then vllm_idle 8000; fi
    done
    for name in nemochonk vllm; do
      if grep -qx "$name" <<< "$running"; then docker stop "$name"; fi
    done
    if ! systemctl is-active --quiet ollama; then sudo systemctl start ollama; fi
    for i in {1..30}; do
      if curl -fs --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null; then
        echo "Ollama bereit. Qwen lädt bei der ersten Anfrage."; exit 0
      fi
      sleep 1
    done
    echo "Ollama antwortet noch nicht."; exit 1 ;;
  27b)  MODEL=RedHatAI/Qwen3.8-27B-NVFP4;         NAME=qwen3.8-nvfp4;    MEM=0.5 ;;
  0.5b) MODEL=Qwen/Qwen2.5-Coder-0.5B-Instruct;   NAME=qwen2.5-coder-0.5b; MEM=0.15 ;;
  *) echo "Modell: 27b, 0.5b mistral5 oder ollama"; exit 1 ;;
esac
source "$MANAGEMENT_DIR/kv-cache.sh"
pgx_kv_plan "$NAME"
if [[ $MEM == 0.5 ]]; then MIN_GIB=64; else MIN_GIB=22; fi
running=$(docker ps --format '{{.Names}}')
# Check every running source container before pause-ollama.sh stops Ollama.
for name in nemochonk vllm; do
  if grep -qx "$name" <<< "$running"; then vllm_idle 8000; fi
done
source "$MANAGEMENT_DIR/pause-ollama.sh" "$MIN_GIB"
if grep -qx nemochonk <<< "$running"; then
  docker stop nemochonk
fi
docker rm -f vllm >/dev/null 2>&1 || true
docker run -d --name vllm --gpus all --ipc host --network host \
  -e HF_HUB_OFFLINE=1 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  eugr/spark-vllm@sha256:d8686cc0da9de31df2df477cebbb3f7f473ac771c8be1c0774f94e477d35220b \
  vllm serve "$MODEL" --served-model-name "$NAME" \
    --host 127.0.0.1 --port 8000 \
    --gpu-memory-utilization "$MEM" --kv-cache-memory-bytes "$kv_bytes" --max-model-len "$kv_context" --max-num-seqs "$kv_parallel"
echo "Startet $NAME ... (Log: docker logs -f vllm). Warte auf API..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  docker ps -q -f name=^vllm$ | grep -q . || { echo "Container beendet – siehe docker logs vllm"; exit 1; }
  sleep 5
done
echo "Bereit: http://127.0.0.1:8000/v1  Modellname: $NAME"
