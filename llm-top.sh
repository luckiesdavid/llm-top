#!/usr/bin/env bash
# Start llm-top; open a separate gnome-terminal when no terminal is available.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
if [ ! -t 1 ]; then
  exec gnome-terminal --title="llm-top" --geometry=80x28 -- python3 "$DIR/llm-top.py" "$@"
fi
exec python3 "$DIR/llm-top.py" "$@"
