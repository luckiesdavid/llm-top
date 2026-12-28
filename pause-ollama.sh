# Wird nur beim manuellen vLLM-Start eingebunden.
if systemctl is-active --quiet ollama; then sudo systemctl stop ollama; fi
trap 'echo "Start abgebrochen. Mit ~/projects/llm-top/run_ollama zurück zu Ollama."' ERR
for i in {1..30}; do
  if awk -v gib="$1" '/^MemAvailable:/ {ok=($2 >= gib*1024*1024)} END {exit !ok}' /proc/meminfo; then break; fi
  if (( i == 30 )); then echo "Weniger als $1 GiB verfügbar. Mit ~/projects/llm-top/run_ollama zurück zu Ollama."; exit 1; fi
  sleep 1
done
[[ $(systemctl show ollama -p ActiveState --value) == inactive ]] || { echo "Ollama ist noch aktiv."; exit 1; }
