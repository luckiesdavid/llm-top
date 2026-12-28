# The same plan drives the vLLM arguments and the llm-top kv preview.
pgx_kv_plan() {
  local result management_dir
  management_dir=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
  result=$(python3 "$management_dir/llm_top_kv.py" "$1") || return 1
  [[ $result =~ ^[1-9][0-9]*\ [1-9][0-9]*\ [1-9][0-9]*$ ]] || return 1
  read -r kv_context kv_parallel kv_bytes <<< "$result"
}
