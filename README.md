# fini-ml

ML pipeline for detecting suspicious events in game server logs. Exports event data from Cloudflare R2, builds training datasets, trains models, and scores events.

## Input Shape

Each input object is expected to look like this:

```json
{
  "serverId": 2227,
  "events": {
    "event:name": [
      {
        "name": "event:name",
        "source": "1",
        "license": "license:...",
        "payload": [],
        "timestamp": 1772380295102,
        "meta": {}
      }
    ]
  }
}
```

The exporter emits one CSV row per event occurrence and repeats `serverId` on every row.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,train]'
```

## Configuration

Create a `.env` file in the repo root. You can copy `.env.example` and fill in the real values.

The CLI loads `.env` automatically before resolving settings, so you can run without passing a long flag list.

## Usage

```bash
cp .env.example .env
fini-ml export
# or: .venv/bin/python -m fini_ml.cli export
```

CLI flags still work and override `.env` values when needed. You can also point to a different file with `--env-file /path/to/file.env`.

For a short bounded run, set `R2_MAX_RUNTIME_SECONDS=10` in `.env` or pass `--max-runtime-seconds 10`. The exporter stops scheduling new objects once the deadline is reached, then finishes any in-flight downloads and writes before exiting cleanly with an updated checkpoint.

For higher throughput on large small-file exports: gzip compression runs at level `1` by default, and checkpoint writes are batched. Tune with `R2_GZIP_COMPRESSLEVEL`, `R2_CHECKPOINT_EVERY_OBJECTS`, and `R2_CHECKPOINT_EVERY_SECONDS`.

If a small number of `serverId` partitions are especially hot, enable parallel write sharding with `R2_WRITE_SHARDS`.

## Build Training Data

After export, coalesce partitioned gzip CSV files under paths like `/mnt/data2/fini-data/export/serverId=312/part-00001.csv.gz`.

```bash
fini-ml build-dataset \
  --input-dir /mnt/data2/fini-data/export \
  --output-path /mnt/data2/fini-data/training/training.csv.gz
```

The command also writes a manifest JSON file next to the output so the sampled training set can be reproduced later.

## Import EventAI Detections

Convert EventAI detection CSV files into labeled training examples:

```bash
fini-ml import-detections \
  --input-path data/eventai.csv \
  --output-path data/suspicious-events/events.csv
```

Convert grouped labeled payload JSON files into labeled training examples with real meta fields preserved:

```bash
fini-ml import-labeled-payloads \
  --input-dir data/labeled-events \
  --output-path data/suspicious-events/events.from-payloads.csv
```

## Train A Model

Provide an events (unlabeled) dataset plus an optional labeled (suspicious) dataset:

```bash
fini-ml train \
  --events-input-path /mnt/data2/fini-data/training/events.csv.gz \
  --labeled-input-path data/suspicious-events/events.csv \
  --output-dir models/runs
```

Events-only anomaly training is also supported:

```bash
fini-ml train \
  --events-input-path /mnt/data2/fini-data/training/events.csv.gz \
  --output-dir models/runs
```

Direct-from-partitions training (no pre-coalesced file needed):

```bash
fini-ml train \
  --events-input-dir /mnt/data2/fini-data/export \
  --labeled-input-path data/suspicious-events/events.csv \
  --output-dir models/runs \
  --sample-max-uncompressed-gb 0.25
```

Key flags:

- `--events-input-path` / `--events-input-dir` — unlabeled event data (required)
- `--labeled-input-path` / `--labeled-input-dir` — labeled suspicious events (optional; enables supervised training)
- `--model` — backend: `catboost` (default), `xgboost`, `random_forest`, `hist_gradient_boosting`, `logistic_regression`
- `--max-unlabeled-ratio` — cap ratio of unlabeled to labeled rows
- `--max-unlabeled-rows` — stop ingesting unlabeled rows early (speeds up training)
- `--no-name-features` — disables event/record name risk lookups; this is now the default because exact-name features can memorize labels rather than generalize
- `--allow-name-features` — opt back into exact-name risk features for comparison experiments only

Each run writes a timestamped directory under `--output-dir`:

```
models/runs/20260317T120000Z/
  config.json
  metrics.json
  manifest.json
  model.pkl
```

Install training dependencies if not already done:

```bash
pip install -e '.[train]'
```

## Score Events

Score a single JSON event payload:

```bash
fini-ml score-event \
  --model-path models/runs/20260317T120000Z/model.pkl \
  --input-path payload.json \
  --pretty
```

Score a directory of JSON payloads:

```bash
fini-ml score-dir \
  --model-path models/runs/20260317T120000Z/model.pkl \
  --input-dir data/labeled-events \
  --output-dir data/scored \
  --workers 16
```

## Standalone Scorer Binary

Build a self-contained scoring binary with PyInstaller:

```bash
./build-scorer.sh
./dist/fini-ml-scorer score-event --model-path models/runs/<run>/model.pkl --input-path payload.json --pretty
./dist/fini-ml-scorer score-dir  --model-path models/runs/<run>/model.pkl --input-dir data/labeled-events --output-dir data/scored
```

On Windows, use `.\build-scorer.ps1`.

## Go Model Runner

The repo also includes a Go runner that wraps the existing Python scorer over stdin/stdout. This keeps HTTP serving and process supervision in Go while reusing the current pickle-based model artifacts.

Build it:

```bash
go build -o ./model-runner ./cmd/model-runner
```

Score a single payload:

```bash
./model-runner score-event \
  --model-path models/runs/<run>/model.pkl \
  --input-path data/labeled-events/<payload>.json \
  --pretty
```

Run the HTTP server:

```bash
./model-runner serve \
  --model-path models/runs/<run>/model.pkl \
  --port 8732
```

Endpoints:

- `GET /health`
- `POST /score-json`
- `POST /score-json-batch`

By default the runner executes `.venv/bin/python -m fini_ml.score_cli`. To point it at the PyInstaller scorer instead, pass `--scorer-exec ./dist/fini-ml-scorer --scorer-module ''`.

## Go Tools

### transform

Post-process exported partition files: filter events, apply the allowlist, and append metadata columns.

```bash
go build ./cmd/transform
./transform \
  --input-dir /mnt/data2/fini-data/export \
  --output-path /mnt/data2/fini-data/training/transformed.csv \
  --workers 16 \
  --min-payload-bytes 512 \
  --log-interval 500000
```

Flags:

- `--input-dir` — directory containing `part-*.csv.gz` files (required)
- `--output-path` — output `.csv` or `.csv.gz` path (required)
- `--workers` — parallel file workers (default: CPU count)
- `--queue-size` — row buffer between workers and writer (default: workers × 4)
- `--flush-rows` — batch size before flushing to disk (default: 4096)
- `--min-payload-bytes` — skip rows whose `payload_json` is smaller than N bytes (default: 0)
- `--log-interval` — log progress every N rows; 0 = disabled (default: 1000000)

Bad input files do not abort the run. Broken gzip streams, malformed CSV, header mismatches, and other per-file errors are logged and skipped.

To add transformation logic, extend `DefaultOperations()` in [internal/transform/operations.go](internal/transform/operations.go).

### sample

Stratified random row sampler for building training corpora from large partition exports.

```bash
go build ./cmd/sample
./sample \
  --input-dir /mnt/data2/fini-data/export \
  --output data/training/events.csv \
  --sample 5000000 \
  --seed 42
```

Flags:

- `--input-dir` — root directory containing `part-*.csv.gz` files (default: `/mnt/data2/fini-data/export`)
- `--output` — output CSV path (default: `data/training/events.csv`)
- `--sample` — number of rows to sample (default: 12000000)
- `--seed` — random seed for reproducibility (default: 42)
- `--workers` — parallel workers; 0 = GOMAXPROCS (default: 0)

## Directory Layout

```
data/                    # all data artifacts (gitignored)
  eventai.csv            # EventAI detection exports
  suspicious-events/     # labeled suspicious event CSV
  labeled-events/        # JSON payloads of labeled events
  training/              # training CSVs produced by `sample`
  scored/                # scored JSON outputs
models/                  # model training outputs (gitignored)
  runs/                  # timestamped training runs
  catboost-info/         # CatBoost training logs
cmd/
  transform/             # Go: CSV transformer binary
  sample/                # Go: stratified row sampler
internal/
  transform/             # Go: csvtransform library
src/fini_ml/             # Python package
  cli.py                 # Main CLI (export, build-dataset, train, import-detections, score*)
  score_cli.py           # Lightweight scorer-only CLI (used for the binary)
scripts/
  convert-positive-events.py
```

## Resume Semantics

Checkpoint state is stored in SQLite. The exporter only advances the checkpoint after a key is finalized, so interrupted runs can resume from the last committed object. Failed keys are recorded in the `failed_objects` table and in logs instead of aborting the whole run.

## CSV Schema

The exporter writes these columns:

- `server_id`, `event_name`, `record_name`, `source`, `license`, `timestamp`
- `payload_json`
- `meta_logged_in`, `meta_is_admin`, `meta_time_since_initialised`
- `meta_coords_x`, `meta_coords_y`, `meta_coords_z`
- `meta_state_json`, `meta_weapons_json`, `meta_shots_json`, `meta_extra_json`
- `source_key`

After `transform`: adds `source_file` and `source_row_number`.

## Testing

```bash
pytest
```
