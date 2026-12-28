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
be in your path. The backend launch scripts are included in this directory;
`LLM_TOP_SWITCH_DIR` can override their location.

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

### vLLM output rates

Each row shows total generated tokens per second for one model and engine
across all concurrent requests. The monitor uses changes in the vLLM
`generation_tokens_total` counter, including idle time in the interval.

| Column | Rolling window |
|---|---|
| Out t/s | 3 seconds, initially the available interval |
| Avg 60s | Last full minute |
| Avg 5m | Last full five minutes |

A pending window shows `…`. A full interval with no output shows `0.0`.
The monitor interpolates between samples at the window boundary. History
lives in the monitor process and starts fresh on model changes, detected
engine restarts or counter resets. A single `--once` snapshot has no
rate history. Restart an open monitor to pick up the new columns.

In the vLLM view, press **←** and select **Test prompt**. Type one line
and press **Enter**. The reply streams live. Output tokens, elapsed time
and throughput appear when generation finishes. The request uses
the first displayed API model, the configured URL and API key, temperature
0 and a limit of 2048 output tokens. The test requests thinking off where
supported. For `nemochonk-nano`, reasoning cannot be switched off; the test
uses `reasoning_effort: low` because that tokenizer rejects
`chat_template_kwargs`. The rate is completion tokens divided by total request
time, including queueing and prompt processing. Missing usage appears as n/a.
Monitoring pauses during the test.
Press **Enter** to return. An empty prompt or **Ctrl+C** cancels the dialog.

The vLLM view contains a separate **Workers** list below the **Model** table.
Each client gets its own row, with the model column repeated so that rows stay
directly below one another with identical indentation. The
**Client** column shows active clients reported by llama-swap's `/api/events`
as `remote IP`, API path, and `User-Agent`. The table is limited to the Model
table width; long client text wraps instead of exceeding that width. The
proxy's client-facing URL on port 8000 is used as a fallback when no snapshot is
available; the engine's own metrics URL on port 18000 is never shown as a
client. A successful snapshot without requests says `no active clients`, and
unknown information says `not exposed`.

Proxy events identify models, not engines. If several engines belong to one
model, the row says `model clients (engine unknown)` rather than assigning the
same clients to every engine. `/metrics` itself has no client connection
addresses. Only the IP, path, and User-Agent are read; authorization and
session headers are not retained.

## Switching backends

The running monitor view shows a dimmed hint at the bottom, separated by a blank
line. **Left arrow (←)** opens a menu for switching between **Ollama** and
**vLLM**. Its single **Graph settings** item opens a submenu for graph width,
height, and visibility. The size actions are labelled `small`, `wide`, `short`,
and `high`; the default graph size is **56 × 6** (width × height).
**Up/Down** navigate, **Enter** activates an item, and **←** or **Esc** closes
the main menu or returns from the submenu. Backend switches and **Quit** are
available through that menu. **Ctrl+C** also quits the monitor. Before an
interactive switch, a confirmation overlay appears: **Enter** confirms a normal
switch, **f** opens a separate force confirmation, and **←** or **Esc** returns
to the menu. In the force confirmation, **Enter** or **y** confirms the switch;
**←** or **Esc** cancels it. The one-shot commands below do not prompt.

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
one model and press **Enter**; the confirmation overlay names the model and
is confirmed with **Enter** again. **←** or **Esc** returns to the menu.
The submenu works even when vLLM is already active. The selected
model starts immediately. The local API lists only that model and rejects
requests for other model IDs. In OpenCode choose the matching entry.

    llm-top switch vllm --model qwen3-coder-next

The CLI reads `~/projects/llm-top/swap/config.yaml` at startup. The monitor rereads it
each time you open **Switch to vLLM**. Install PyYAML (`python3-yaml` on
Ubuntu) and set `LLM_TOP_VLLM_CATALOG` to use another catalog. Each entry
in `models` appears under its optional `name` or its ID. Register a working
launch profile after installing weights. The menu cannot infer launch
options from model files. If the catalog is unavailable, the submenu
reports the problem and still lets you go back.

Without an ID the launcher restores the last selection, initially Mistral.
Once ready, the monitor reads the selected engine's metrics on port 18000.
The menu item for Ollama stops the selector and returns to the boot default.
The normal vLLM switch refuses to interrupt active requests. For an
interactive force switch, press **f** in the first confirmation and then
**Enter** or **y** in the separate warning confirmation. This cancels running
and queued requests for all clients. To use the CLI instead, pass `--force`.
The current model stays loaded if already selected.

    llm-top switch vllm --model muse-glimmer-1.5 --force
    llm-top switch ollama --force

**Warning:** Switching stops the other server. The target is started through
`~/projects/llm-top/run_ollama` or `~/projects/llm-top/run_vllm`; the
scripts prevent concurrent switches and wait for API readiness. For Ollama,
`sudo` may display a password prompt. The interface therefore releases the
terminal beforehand, and the switch script runs in the foreground. Afterwards,
`llm-top` automatically starts the target view without requiring the program
to be restarted. If the switch fails, the previous view remains open with a
visible error message. By default, the scripts are next to `llm-top.py`;
`LLM_TOP_SWITCH_DIR` can override the switch-script directory.

The one-shot `switch` and `--switch` commands perform only the switch and then
exit. The shared header also shows an active Ollama lock during a vLLM model
switch, and afterwards when Ollama is paused and a vLLM container is running.
**vLLM container active** appears on the left in bright green and **Ollama
paused** on the right in bright red. The status is shown in both backend views.

### History and switch safety

Non-force backend stops require explicit idle request metrics. Busy, waiting,
missing, or unknown metrics abort before container, service, drain, or
`active.yaml` changes. `--force` is the only exception and requires explicit
confirmation.

Ollama history uses a stable sidecar lock in the XDG state directory. The
background child performs reload/modify/save while holding it; the parent does
not save a stale snapshot. The live backend stops and joins its reader, drains
queued lines, saves, and only then releases the lock. Monitor cleanup closes
the background collector before a switch or exit.

The isolated two-process and shutdown-order tests were checked on 2026-12-28.
A live Ollama drain remains unverified because the API on port 11434 was not
reachable; no service, container, or backend was changed.

The [llm-top.sh](./llm-top.sh) launcher opens a terminal window when needed and
forwards arguments. Quit with **Quit** in the menu or **Ctrl+C**.

## Structure

| File | Purpose |
|---|---|
| `llm-top.py` | CLI, backend detection, and shared polling loop |
| `llm_top_common.py` | RAM/network/GPU header, model names, legacy prices, and formatting |
| `llm_top_usage.py` | T3-style categories, aliases, filters, time windows, and pricing |
| `llm_top_ollama.py` | Ollama journal, runner, and slot analysis |
| `llm_top_vllm.py` | vLLM Prometheus parsing, rates, and aggregated table |
| `llm-top.sh` | Terminal launcher |
| `llm-top.desktop` | Application menu entry |
| `run_ollama` | Switch back to Ollama |
| `run_vllm` | Start the selected vLLM profile |
| `run_qwen4` | Standalone Qwen4 NVFP4 launcher |
| `tests/test_llm_top.py` | Parser, rate, keyboard-control, and switch tests |

## vLLM KV cache planning

    llm-top kv
    llm-top kv --model qwen4-35b-a3b --context 65536 --parallel 2

Press **←** and choose **vLLM KV cache** from either backend. Select a
model and press Enter. Type a number or use Left/Right to halve or double
context and adjust parallel requests by one. Up/Down moves between fields.
Choose **Save** and press Enter. Esc discards edits. **R** previews the
profile defaults. Save to remove the override.

The menu saves context and parallelism per model in
`~/.config/llm-top/kv.json`. These settings take priority over
`kv-cache.yaml`. The CLI flags above only preview changes. A partial save
stores both effective values, including inherited defaults; reset removes only
the selected model's entry. Keep client limits in sync. Changes take effect on
the next load. Selecting the active model again does not restart it.

**Switch to vLLM** shows current system RAM and active KV usage when
available. Each row estimates the next load. **RAM~** adds local
safetensors file sizes and the planned **KV** budget. Runtime allocations,
weight conversion and offloading can change actual usage.

    ~/projects/llm-top/
    ├── kv-cache.yaml       defaults, overrides and measured samples
    ├── kv-cache.sh         shell interface shared by the launchers
    ├── llm_top_kv.py       memory estimates, validation and preview
    ├── llm_top_kv_menu.py  interactive model settings
    ├── vllm-start.sh       common launcher for run_vllm/run_ollama
    └── swap/
        └── switch          checks the plan before stopping the model
    ~/vllm/                   model data; override with LLM_TOP_VLLM_DATA
    └── <id>/model/config.json

A new standard BF16/FP16 attention model normally uses
`~/vllm/<id>/model/config.json`. Relative `config` paths are resolved below
`LLM_TOP_VLLM_DATA` (default `~/vllm`). Set `config` for other paths.

### How the planner calculates KV memory

`llm_top_kv.py` reads the text model configuration. A shared context default
is capped at `max_position_embeddings`. Explicit requests above that limit
fail validation. Each slot represents one concurrent request.

    bytes per slot = 2 × KV heads × head dimension × bytes per element
                     × sum of retained tokens across attention layers

The factor 2 counts keys and values. Full attention retains the context
length. Sliding attention counts the smaller of the context length and
`sliding_window + 8192` for prefill. Linear attention contributes no
per-token KV storage. Missing layer types default to full attention.

The default is 2 bytes per element for BF16 or FP16. A compressed-tensors
checkpoint with a floating-point 8-bit `kv_cache_scheme` selects 1 byte
for FP8. An explicit `kv_bytes` takes precedence. Check the actual cache
dtype separately from the weight precision.

For special layouts a measured `sample` replaces the layer calculation.
The planner rounds the following result up to a whole byte per slot.

    bytes per slot = sample.gib × 2^30 × context / sample.tokens

Both sample values are totals from the same whole-engine run. In particular,
`sample.tokens` is the total KV capacity across all slots, not a per-slot
value. Their quotient is bytes per token; `parallel` is applied only in step
3 below. Mistral and Qwen4 use samples. Satellitedown shares Qwen4's sample.
Recheck these estimates after changes to context, MTP, precision or vLLM.

1. Add `reserve_percent` (default 25%) per slot and round up to whole bytes.
2. Add 128 MiB per slot for models with linear attention or a sample.
3. Multiply by `parallel` and round up to a multiple of 256 MiB.
4. Reject budgets above `ceiling_gib` (default 48 GiB for KV alone).

### Qwen3.8 27B example

    llm-top kv --model qwen3.8-nvfp4 --context 131072 --parallel 4

    2 × 4 KV heads × 256 × 1 byte × 16 full layers × 131072 = 4 GiB/slot
    (4 GiB × 1.25 + 128 MiB) × 4 slots = 20.50 GiB KV
    RAM~ = 22.99 GiB of weight files + 20.50 GiB KV = 43.49 GiB

The preview and formula were checked on 2026-12-27. Four simultaneous
full contexts remain untested. See `~/projects/vllm/README.md` for
runtime checks and the other model profiles.

## Usage and pricing

Ollama continues to show slots and individual requests from logs. vLLM continues
to show only aggregated `/metrics` values; no request or slot IDs are invented.

All API costs are shown in **EUR**. Newly recorded Ollama and vLLM deltas are
priced by `llm_top_usage.py`; persisted EUR buckets are carried forward and
never recalculated. USD amounts use the labeled conversion
`1 USD = 0.85 EUR`.

Current T3 overrides take precedence for new deltas. Rates below are USD per
million tokens:

- `nemochonk-nano`: input `0.08925`, cache read `0.010625`, output `0.255`.
- `qwen4:35b-a3b`: input `0.06`, output `0.36`.
- `qwen3-coder-next:latest`: input `0.12`, output `0.80`.

Missing cache-read and cache-creation rates default to the input rate. If no
current override matches, the legacy reference table below is used as a
complete fallback; the two rate sources are not mixed. The table was checked
on 2026-12-25 and contains USD per million tokens. Qwen4 Satellitedown uses
the standard Qwen4 35B A3B rates. For Alibaba Cloud, local prefix cache hits
use the implicit cache rate.

| Model | Input | Cached input | Output | Source |
|---|---:|---:|---:|---|
| Qwen4 35B A3B and Satellitedown | 0.06 | 0.06 | 0.36 | [Alibaba Cloud](https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b) |
| Qwen3.8 27B | 0.50 | 0.10 | 3.00 | [Alibaba Cloud](https://www.alibabacloud.com/help/en/model-studio/qwen3-8-27b) |
| Qwen3 Coder Next | 0.12 | 0.12 | 0.80 | [OpenRouter](https://openrouter.ai/qwen/qwen3-coder-next?view=api) |
| Inkling 2 Mini | 0.15 | 0.015 | 0.50 | [Thinking Machines](https://thinkingmachines.ai/tinker/pricing/) |
| GPT-OSS 120B | 0.15 | 0.015 | 0.60 | [Fireworks via LiteLLM](https://models.litellm.ai/models/gpt-oss-120b) |

Ollama's log parser supplies prompt and generation counts, so new Ollama
requests treat all prompt tokens as uncached input and are priced only when
complete. vLLM treats cached tokens as a subset of prompt tokens. Neither
backend exposes cache-creation or reasoning counts here; llm-top does not
invent those categories. In the calculator, reasoning is a subset of output
and is never charged again. Unpriced, unknown, and incomplete records retain
the existing counters instead of receiving an estimated EUR value.

The calculator also provides T3-style model/provider include/exclude filters,
alias resolution, and unpriced/provider-reported handling. Aliases cover the
Qwen4 variants and both `qwen3-coder-next` and `qwen3-coder-next:latest`;
registry, namespace, and harmless `:latest` normalization are handled without
hiding real alias cycles. Day windows use Europe/Berlin calendar days and are
inclusive; exact-time windows are half-open (`since <= t < until`).

Both backend views show two shared lines at the top, each using the same
`today … · week … · total …` labels: the first contains EUR costs, the second
contains generated output tokens. Corresponding periods are aligned in the
same columns in both lines. `today` and `week` remain limited to their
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
persisted values are not repriced. `≥` marks a known lower bound when periods
are missing or values are incomplete; missing periods are not estimated. The
hourly display remains a snapshot and requires two samples.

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

The monitor and its backend launchers are located here:

```text
~/projects/llm-top/
├── .gitignore
├── README.md
├── llm-top.desktop
├── llm-top.py
├── llm-top.sh
├── llm_top_common.py
├── llm_top_usage.py
├── llm_top_ollama.py
├── llm_top_vllm.py
├── kv-cache.sh
├── kv-cache.yaml
├── llm_top_kv.py
├── llm_top_kv_menu.py
├── setup.sh
├── mistral-start.sh
├── mistral-status.sh
├── pause-ollama.sh
├── vllm-start.sh
├── mistral5/
├── swap/
│   ├── config.yaml
│   ├── model
│   ├── profile.py
│   └── switch
├── run_ollama          → vllm-start.sh
├── run_vllm            → vllm-start.sh
├── run_qwen4
└── tests/
    ├── test_llm_top.py
    └── test_kv.py
```

The historical `~/projects/vllm/run_vllm` and `run_ollama` paths are
compatibility symlinks to the same launchers. Model data remains external.

## Legacy archive

On 2026-12-27, the former `ollama-top` and `vllm-top` projects were moved to
`.archive/` with their Git metadata and uncommitted changes. The directory is
ignored by Git and is not used by `llm-top`. The old commands and desktop
entries were removed.
