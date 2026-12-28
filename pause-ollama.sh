# Wird nur beim manuellen vLLM-Start eingebunden.
ollama_idle(){
  curl -fsS --max-time 4 http://127.0.0.1:11434/metrics |
    awk '
      /^ollama_requests_running[{ ]/{seen_running=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      /^ollama_requests_waiting[{ ]/{seen_waiting=1; if ($2 !~ /^[0-9]+([.][0-9]+)?$/) invalid=1; else busy+=$2}
      END{exit !(seen_running && seen_waiting && !invalid && busy==0)}
    ' || { echo 'Ollama-Anfragen aktiv oder Status unbekannt. Wechsel abgebrochen.'; exit 1; }
}
if systemctl is-active --quiet ollama; then
  ollama_idle
  sudo systemctl stop ollama
fi
trap 'echo "Start abgebrochen. Mit ~/projects/llm-top/run_ollama zurück zu Ollama."' ERR
for i in {1..30}; do
  if awk -v gib="$1" '/^MemAvailable:/ {ok=($2 >= gib*1024*1024)} END {exit !ok}' /proc/meminfo; then break; fi
  if (( i == 30 )); then echo "Weniger als $1 GiB verfügbar. Mit ~/projects/llm-top/run_ollama zurück zu Ollama."; exit 1; fi
  sleep 1
done
[[ $(systemctl show ollama -p ActiveState --value) == inactive ]] || { echo "Ollama ist noch aktiv."; exit 1; }
