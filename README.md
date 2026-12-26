# llm-top

A shared terminal monitor for **Ollama** and **vLLM**. The app combines the
system display, model names, and API prices from both previous programs while
preserving their different data sources and semantic limitations.

## Installation on Linux

```bash
mkdir -p ~/projects ~/.local/bin
git clone https://github.com/luckiesdavid/llm-top.git ~/projects/llm-top
ln -s ~/projects/llm-top/llm-top.py ~/.local/bin/llm-top
```

For the `llm-top` command and the optional GNOME launcher, `~/.local/bin` must
be in your path. The external scripts used by `switch` must be configured
separately.

## Starting

```bash
# Detect the backend automatically
python3 ~/projects/llm-top/llm-top.py

# Select a backend explicitly
python3 ~/projects/llm-top/llm-top.py --backend ollama
python3 ~/projects/llm-top/llm-top.py --backend vllm

# Query vLLM at another address or once as plain text
python3 ~/projects/llm-top/llm-top.py --backend vllm --url http://127.0.0.1:8000 --once

# Show all options, examples, and key combinations
python3 ~/projects/llm-top/llm-top.py --help
```

`--once` removes colors and terminal control codes even when output is attached
to a terminal. They are also removed automatically for redirected output.
`LLM_TOP_BACKEND=ollama` or `LLM_TOP_BACKEND=vllm` sets the default backend.
`VLLM_URL` and `VLLM_API_KEY` are handled like they are by `vllm-top`. With
`--backend auto`, no backend is guessed when both are reachable at the same
time; an explicit selection is then required.

The second line shows the monitored backend and its OpenAI base URL in the
dashboard, menus and one-shot output. For local defaults, `LAN` means the
machine can connect to its own default-route IPv4 address on port 8000 or
11434. Check firewall access from the client separately. With `local`, use
the loopback URL on the server or through SSH. The LAN IP identifies the
SSH host. Custom vLLM URLs use the configured address.

## Switching backends

The running monitor view shows a dimmed hint at the bottom, separated by a blank
line. **Left arrow (←)** opens a menu for switching between **Ollama** and
**vLLM**. Its single **Graph settings** item opens a submenu for graph width,
height, and visibility. The size actions are labelled `small`, `wide`, `short`,
and `high`; the default graph size is **56 × 6** (width × height).
**Up/Down** navigate, **Enter** activates an item, and **←** or **Esc** closes
the main menu or returns from the submenu. Backend switches and **Quit** are
available through that menu. **Ctrl+C** also quits the monitor. Before an
interactive switch, a confirmation prompt appears. **No** (the default), EOF, or
**Ctrl+C** at that prompt cancels the switch and keeps the current view. The
one-shot commands below do not prompt.

Graph size and visibility settings last only for the current session. They
survive backend switches within the same process, but are reset after a restart
and are not saved in the XDG state directory.

Switching uses the same existing scripts as the one-shot commands:

```bash
llm-top switch ollama
llm-top switch vllm
# Alternatively:
llm-top --switch ollama
llm-top --switch vllm
```

On PGX, press **←** and choose **Switch to vLLM**. Use ↑ or ↓ to select
one model, press Enter, then confirm with **y**. Esc returns to the main
menu. The submenu works even when vLLM is already active. The selected
model starts immediately. The local API lists only that model and rejects
requests for other model IDs. In OpenCode choose the matching entry.

    llm-top switch vllm --model qwen3-coder-next

Without an ID the launcher restores the last selection, initially Mistral.
Once ready, the monitor reads the selected engine's metrics on port 18000.
The menu item for Ollama stops the selector and returns to the boot default.
Finish active requests before switching services.

**Warning:** Switching stops the other server. The target is started through
`~/projects/vllm/run_ollama` or `~/projects/vllm/run_vllm`; the scripts prevent
concurrent switches and wait for API readiness. For Ollama, `sudo` may display a
password prompt. The interface therefore releases the terminal beforehand, and
the switch script runs in the foreground. Afterwards, `llm-top` automatically
starts the target view without requiring the program to be restarted. If the
switch fails, the previous view remains open with a visible error message.
`LLM_TOP_SWITCH_DIR` can override the switch-script directory.

The one-shot `switch` and `--switch` commands perform only the switch and then
exit. The shared header also shows an active Ollama lock during a vLLM model
switch, and afterwards when Ollama is paused and a vLLM container is running.
**vLLM container active** appears on the left in bright green and **Ollama
paused** on the right in bright red. The status is shown in both backend views.

The [llm-top.sh](./llm-top.sh) launcher opens a terminal window when needed and
forwards arguments. Quit with **Quit** in the menu or **Ctrl+C**.

## Structure

| File | Purpose |
|---|---|
| `llm-top.py` | CLI, backend detection, and shared polling loop |
| `llm_top_common.py` | RAM/network/GPU header, model names, prices, and formatting |
| `llm_top_ollama.py` | Ollama journal, runner, and slot analysis |
| `llm_top_vllm.py` | vLLM Prometheus parsing, rates, and aggregated table |
| `llm-top.sh` | Terminal launcher |
| `llm-top.desktop` | Application menu entry |
| `tests/test_llm_top.py` | Parser, rate, keyboard-control, and switch tests |

Ollama continues to show slots and individual requests from logs. vLLM continues
to show only aggregated `/metrics` values; no request or slot IDs are invented.

All API costs are shown in **EUR**. USD list prices are converted using
`1 USD = 0.85 EUR`; time-limited promotions are not included. Bienenelfe-1.1
uses the rounded Opper list prices `0.41/0.77 USD`. For `nemochonk-nano`
(Mistral 5 Nano), the official rounded EUR list prices are input `0.0892 €`,
cached input `0.0106 €`, and output `0.255 €` per million tokens. Cached prompt
tokens use the separate cache price instead of the normal input price. Ollama's
current log parser does not expose cached-token counts, so its cache discount
cannot be applied; vLLM handles cached input tokens separately. Existing
persisted EUR history values are not recalculated.

Reference rates checked on 2026-12-25, in USD per million tokens.
Qwen4 Satellitedown uses the standard Qwen4 35B A3B rates.
For Alibaba Cloud, local prefix cache hits use the implicit cache rate.

| Model | Input | Cached input | Output | Source |
|---|---:|---:|---:|---|
| Qwen4 35B A3B and Satellitedown | 0.06 | 0.003 | 0.36 | [Alibaba Cloud](https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b) |
| Qwen3.8 27B | 0.50 | 0.10 | 3.00 | [Alibaba Cloud](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-27b) |
| Qwen3 Coder Next | 0.12 | 0.07 | 0.80 | [OpenRouter](https://openrouter.ai/qwen/qwen3-coder-next?view=api) |
| Inkling 2 Mini | 0.15 | 0.015 | 0.50 | [Thinking Machines](https://thinkingmachines.ai/tinker/pricing/) |
| GPT-OSS 120B | 0.15 | 0.015 | 0.60 | [Fireworks via LiteLLM](https://models.litellm.ai/models/gpt-oss-120b) |

Both backend views show a shared EUR line at the top:
`today … · week … · total …`. `today` and `week` remain limited to their
respective dates; the week runs from Monday through Sunday. Each number sums
the known values from both backends.

- Ollama incrementally analyzes journal lines after the saved timestamp.
  Older lines provide context only and cannot add costs twice. Persisted
  totals survive PGX boots; without a trustworthy position, no new EUR values
  are invented.
- vLLM stores aggregated `/metrics` snapshots in XDG state. The first sample is
  only a baseline; only observed, nonnegative counter deltas are counted. A PGX
  reboot discards the old snapshot but keeps persisted totals. Missing periods
  and midnight boundaries are not extrapolated.

**total** is the durable known subtotal across restarts and PGX boots. Existing
persisted EUR values are not repriced. `≥` marks missing or unpriceable values;
missing periods are not estimated. The hourly display remains a snapshot and
requires two samples.

## Installation as a command

```bash
chmod +x ~/projects/llm-top/llm-top.py ~/projects/llm-top/llm-top.sh
ln -s ~/projects/llm-top/llm-top.py ~/.local/bin/llm-top
cp ~/projects/llm-top/llm-top.desktop ~/.local/share/applications/
```

Afterwards, `llm-top` or `llm-top --backend vllm` is sufficient. To remove it:

```bash
rm ~/.local/bin/llm-top ~/.local/share/applications/llm-top.desktop
```

## Tests

```bash
cd ~/projects/llm-top
python3 -m unittest discover -s tests -v
```

Python 3.8 or newer and the respective backend are required. Ollama needs read
access to its systemd journal and optionally `nvidia-smi`; vLLM needs the
Prometheus `/metrics` endpoint.

## llm-top – directory structure

Run `llm-top` to start the monitor for Ollama and vLLM. The command
`~/.local/bin/llm-top` points to `~/projects/llm-top/llm-top.py`.

The following files are tracked in Git.

```text
~/projects/llm-top/
├── .gitignore
├── README.md
├── llm-top.desktop
├── llm-top.py
├── llm-top.sh
├── llm_top_common.py
├── llm_top_ollama.py
├── llm_top_vllm.py
└── tests/
    └── test_llm_top.py
```
