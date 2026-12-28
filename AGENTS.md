# PGX · llm-top und vLLM-Modelle

## Zweck

Diese Datei enthält Arbeitsregeln für `llm-top` auf dem PGX und eine
Anleitung zum Einbinden zusätzlicher vLLM-Modelle. `llm-top` ist ein
Monitor und Wechselwerkzeug, aber kein Modell-Installer.

Vor Arbeiten am lokalen KI-Setup zuerst lesen:

```text
~/docs/README-DGX-Spark-KI-Setup.md
~/docs/README-Neuinstallation.md
~/projects/vllm/README.md
```

## Sicherheitsregeln

- Ollama ist der Bootstandard. vLLM und Ollama beanspruchen denselben
  GB10-Speicher; beide Backends nicht gleichzeitig starten.
- Vor jedem Modellwechsel laufende und wartende Anfragen beenden.
- `--force` bricht Anfragen aller Clients ab. Nur nach ausdrücklicher
  Freigabe und aus einem nachvollziehbaren Grund verwenden.
- `run_vllm` ohne Modell-ID startet die zuletzt gewählte Wahl; anfangs
  ist das Mistral-Profil vorgesehen.
- Die API unter Port 8000 zeigt nur das aktuell gewählte Modell.
- OpenCode führt eine eigene Modellliste. Ein Katalogeintrag allein
  macht ein Modell dort nicht sichtbar.
- Keine Passwörter, Tokens oder Kopplungscodes dokumentieren.
  Geprüften Zustand mit Datum und Zielprofil trennen.

## Normale Bedienung

```bash
llm-top
llm-top switch vllm --model <modell-id>
llm-top switch ollama

# Direkt ohne llm-top:
~/projects/llm-top/run_vllm <modell-id>
~/projects/llm-top/run_ollama
```

Status und Diagnose:

```bash
systemctl --user status pgx-swap
curl -fsS http://127.0.0.1:8000/running
curl -fsS http://127.0.0.1:8000/v1/models
journalctl --user -u pgx-swap -n 50 --no-pager
docker ps
```

## Dateistruktur

```text
~/projects/llm-top/                 Monitor und Wechselwerkzeuge
├── llm-top.py                     CLI und interaktiver Monitor
├── run_vllm                       → vllm-start.sh
├── run_ollama                     → vllm-start.sh
├── run_qwen4                      separates Einzelstartskript
├── vllm-start.sh                  gemeinsamer Starter
├── kv-cache.sh, kv-cache.yaml     KV-Planung und Vorgaben
├── llm_top_kv.py, llm_top_kv_menu.py
├── setup.sh                       Installer
├── mistral-start.sh, mistral-status.sh
├── pause-ollama.sh
├── mistral5/                      Mistral-Rezept und Installation
├── swap/                          Katalog, Profile und Wechsellogik
└── README.md                      Projekt-Dokumentation
~/projects/vllm/README.md          Modellprofile und Downloads
~/projects/vllm/run_vllm, run_ollama  Kompatibilitätslinks
~/vllm/<modell-id>/                externe Modelldaten
~/.config/opencode/opencode.json   OpenCode-Anbieter und Modellliste
```

`LLM_TOP_VLLM_DATA` wählt die Modelldatenwurzel (Standard `~/vllm`);
relative KV-Konfigurationspfade werden darunter aufgelöst. Die alten
Managementpfade unter `~/vllm` sind Kompatibilitätslinks auf das Projekt.

## Neues, bereits heruntergeladenes Modell einbinden

Die folgende Checkliste ist kein pauschales Rezept für jedes Modell.
Modelle benötigen unterschiedliche Startparameter, Parser und
Speichereinstellungen.

### 1. Modell, Dateien und Speicher prüfen

- Modell-ID, Hugging-Face-Repository, Revision und Dateiformat festlegen.
- Prüfen, ob GB10/ARM64, Container und vLLM-Version das Modell
  unterstützen.
- Speicherplatz und Speicherbedarf vor dem Download abschätzen:

```bash
df -h ~
du -sh ~/vllm ~/models ~/.cache/huggingface 2>/dev/null
nvidia-smi
```

- Bei NVFP4, Marlin, MTP oder besonderen Parsern die kompatiblen
  Parameter aus dem jeweiligen Modellrezept übernehmen.

### 2. Heruntergeladene Dateien prüfen

Je nach Modell können folgende Dateien und Verzeichnisse vorhanden sein:

```text
~/vllm/<modell-id>/
├── fetch.py
├── manifest.json
├── model/
├── cache/
├── flashinfer/
└── ready
```

Dies ist kein einheitliches Schema für alle Modelle. Revision,
Dateigrößen und Prüfsummen müssen zum heruntergeladenen Modell passen.
Ein `ready`-Marker darf erst nach vollständiger Prüfung gesetzt werden.

Bei einem Hugging-Face-Cache-Modell stattdessen den jeweiligen Snapshot
und die Revision prüfen. Den gesamten Cache nicht pauschal löschen.

Mistral ist ein Sonderfall: Gewichte liegen unter `~/models`, Laufzeitcode
und Logs unter `~/nemochonk`. Das Managementrezept liegt im Projekt. Diese
Struktur nicht auf andere Modelle übertragen.

### 3. Startprofil ergänzen

In `~/projects/llm-top/swap/model` einen eigenen `case`-Zweig für die Modell-ID
ergänzen. Dabei insbesondere prüfen:

- Modellverzeichnis und `ready`-Marker beziehungsweise Downloadprüfung
- vLLM-Argumente und Parser
- Speicherbudget, Kontext und Parallelität nach der folgenden Anleitung
- Containername und `cmdStop`
- Offline-Modus und Mounts

Bestehende `case`-Zweige nicht ohne Grund verändern. Geänderte
Startparameter wirken erst beim nächsten Modellstart.

#### KV-Cache und RAM für neue oder geänderte Modelle

    llm-top kv
    llm-top kv --model qwen3.8-nvfp4 --context 131072 --parallel 4

Nach dem Katalogeintrag die tatsächliche Modell-ID prüfen. Die Vorschau
ändert keine Dienste. Für Menü, CLI und Starter dieselbe Berechnung in
`llm_top_kv.py` verwenden. Die genaue Formel steht in der Projekt-README
unter „How the planner calculates KV memory“.

    ~/projects/llm-top/
    ├── kv-cache.yaml        Vorgaben, Modellpfade und Messwerte
    ├── llm_top_kv.py        Berechnung und Vorprüfung
    └── llm_top_kv_menu.py   Vorschau und Bearbeitung
    ~/.config/llm-top/kv.json   gespeicherte Menüwerte je Modell
    ~/projects/llm-top/kv-cache.sh          Übergabe an die Startskripte

- Standardpfad ist `~/vllm/<id>/model/config.json`. Andere Pfade in
  `kv-cache.yaml` unter `models` mit `config` angeben. Menüwerte für
  `context` und `parallel` haben Vorrang vor den Modellwerten und den
  globalen Vorgaben. R und Save im KV-Menü entfernen die eigenen Werte.
- Je Slot die über alle Schichten gehaltenen Tokens mit 2 für K und V,
  KV-Köpfen, Kopfbreite und Bytes je Element multiplizieren. Volle
  Schichten zählen den ganzen Kontext, lokale höchstens das Fenster
  plus 8192 Tokens. Lineare Schichten erhalten eine Zustandsreserve.
- Den KV-Datentyp unabhängig von der Gewichtsquantisierung prüfen.
  Standard sind 2 Bytes. Ein FP8-Schema in `kv_cache_scheme` bei
  `compressed-tensors` ergibt 1 Byte. Ein explizites `kv_bytes` hat
  Vorrang und muss zum tatsächlichen Startprofil passen.
- Für Sonderarchitekturen `sample.gib` und `sample.tokens` aus demselben
  Lauf erfassen. Cache-Größe durch gesamte Tokenkapazität teilen und
  mit der Kontextlänge multiplizieren. Bei Änderungen an MTP, vLLM,
  Kontext oder Präzision die Kalibrierung prüfen.
- Pro Slot standardmäßig 25 % Reserve und bei linearen Schichten oder
  Messwerten zusätzlich 128 MiB einplanen. Mit der Slotzahl multiplizieren,
  auf 256 MiB aufrunden und gegen `ceiling_gib` prüfen (Standard 48 GiB).
  Die Grenze gilt nur für den Cache. RAM~ enthält die Safetensors-Größen
  und den Cache bereits. Laufzeitspeicher separat prüfen.
- Vor dem Entladen mit `pgx_kv_plan` prüfen. Im Starter `kv_context`,
  `kv_parallel` und `kv_bytes` gemeinsam übernehmen. Die Shell-Variable
  `kv_bytes` enthält das gesamte Budget für `--kv-cache-memory-bytes`.
  Der gleichnamige YAML-Wert bezeichnet Bytes pro Element.
- Nach dem Laden die von vLLM gemeldete Parallelität mit dem Ziel
  vergleichen. Bei Änderungen die Tests in `tests/test_kv.py` und
  die Menütests prüfen. Vorschau und Lasttest getrennt dokumentieren.

Für Qwen3.8 27B ergab die Vorschau am 27.12.2026 bei 4 × 131072 Tokens
mit FP8 16 GiB Grundbedarf und 20,5 GiB inklusive Reserven.
Ein Lasttest mit vier vollen Kontexten steht aus.

### 4. Katalogeintrag ergänzen

In `~/projects/llm-top/swap/config.yaml` unter `models` einen Eintrag anlegen.
Beispielschema, nicht unverändert kopieren:

```yaml
"<modell-id>":
  name: "<Anzeigename>"
  cmd: /home/lenovo/projects/llm-top/swap/model <modell-id>
  cmdStop: docker stop -t 25 pgx-qwen
  concurrencyLimit: 64
  proxy: http://127.0.0.1:18000
  checkEndpoint: /health
```

IDs, Containername und Startparameter müssen zum Modell passen. Bei
Mistral ist der Containername `nemochonk`.

concurrencyLimit gilt pro Modell für offene Anfragen einschließlich
Warteschlange. Die vLLM-Slots werden separat in llm-top eingestellt.

Anschließend die Konfiguration validieren:

```bash
~/projects/llm-top/swap/llama-swap -validate \
  -config ~/projects/llm-top/swap/config.yaml
```

`active.yaml` wird normalerweise durch den Wechsel und `profile.py`
erzeugt. Nicht als Ersatz für `config.yaml` bearbeiten. Bei einer
manuellen Wiederherstellung vorher sichern und validieren.

### 5. OpenCode registrieren

In `~/.config/opencode/opencode.json` unter `providers.gb10.models`
einen Eintrag für dieselbe Modell-ID anlegen. Name, Kontextlimit,
Ausgabelimit und Fähigkeiten an das getestete Modell anpassen.

Das bisherige Zielprofil für die vorhandenen Modelle verwendet 131072
Tokens Kontext und 16384 Tokens Ausgabe. Das ist kein automatisch
gültiger Wert für jedes neue Modell.

Danach:

```bash
opencode reload
systemctl --user restart opencode-web
opencode models
```

### 6. llm-top prüfen

`llm-top` liest standardmäßig `~/projects/llm-top/swap/config.yaml`; alternativ kann
`LLM_TOP_VLLM_CATALOG` verwendet werden. PyYAML wird benötigt. Der
Katalog wird beim Start und beim Öffnen der Modellauswahl erneut gelesen.
Für einen neuen Eintrag ist normalerweise keine Python-Codeänderung
nötig.

```bash
llm-top switch vllm --model <modell-id>
# oder ohne Monitor:
~/projects/llm-top/run_vllm <modell-id>
```

### 7. Funktion und Rückweg testen

Nach dem Start prüfen:

```bash
curl -fsS http://127.0.0.1:8000/running
curl -fsS http://127.0.0.1:8000/v1/models
```

Erwartet werden der Zustand `ready` und genau die gewählte Modell-ID.
Zusätzlich einen kurzen Chat und, falls verfügbar, Tool-Aufrufe testen.
Vorhandene Tests mit `probe` und `tool-probe` nur nach Prüfung der
jeweiligen Modellunterstützung ausführen.

Zum Beenden des Tests oder bei Fehlern:

```bash
~/projects/llm-top/run_ollama
# oder zum bisherigen vLLM-Modell:
~/projects/llm-top/run_vllm <bisherige-modell-id>
```

## Modell entfernen

- Zuerst alle Anfragen beenden und zu Ollama oder einem anderen
  funktionierenden Modell wechseln.
- Katalogeintrag, Startfall und OpenCode-Eintrag entfernen.
- Konfigurationvalidierung und OpenCode-Neuladen wiederholen.
- Nur modellspezifische Dateien löschen, nach Sicherung und Prüfung.
  Gemeinsame Hugging-Face-Caches und Docker-Images nicht pauschal
  entfernen.

## Dokumentation und Tests

Nach einer Modelländerung die betroffenen Anleitungen aktualisieren.
Geprüften Zustand mit Datum festhalten und von ungeprüften
Zielparametern unterscheiden.

Bei Änderungen am `llm-top`-Code:

```bash
cd ~/projects/llm-top
python3 -m unittest discover -s tests
```
