# R2 JSON Exporter

This tool streams JSON objects from a Cloudflare R2 bucket, flattens event data into CSV rows, and writes gzip-compressed CSV partitions grouped by `serverId`.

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

The CLI now loads `.env` automatically before resolving settings, so you can run the export without passing a long flag list.

## Usage

```bash
cp .env.example .env
.venv/bin/python -m r2_exporter.cli export
```

CLI flags still work and override `.env` values when needed. You can also point to a different file with `--env-file /path/to/file.env`.

For a short bounded run, set `R2_MAX_RUNTIME_SECONDS=10` in `.env` or pass `--max-runtime-seconds 10`. The exporter stops scheduling new objects once the deadline is reached, then finishes any in-flight downloads and writes before exiting cleanly with an updated checkpoint.

For higher throughput on large small-file exports, the defaults now favor speed: gzip compression runs at level `1`, and checkpoint writes are batched instead of committing on every object. You can tune these with `R2_GZIP_COMPRESSLEVEL`, `R2_CHECKPOINT_EVERY_OBJECTS`, and `R2_CHECKPOINT_EVERY_SECONDS`.

If a small number of `serverId` partitions are especially hot, enable parallel write sharding with `R2_WRITE_SHARDS`. That lets multiple workers write different files under the same `serverId` directory concurrently instead of contending on a single gzip handle.

## Build Training Data

After export, training data can be coalesced from partitioned gzip CSV files under paths like `/mnt/data2/fini-data/export/serverId=312/part-00001.csv.gz`.

The training-data builder walks all `part-*.csv.gz` files under the configured input directory, shuffles them with a fixed seed, and streams rows into one coalesced output until the uncompressed data budget is reached. The default budget is 12 GB of decoded CSV content.

```bash
.venv/bin/python -m r2_exporter.cli build-training-set \
  --input-dir /mnt/data2/fini-data/export \
  --output-path /mnt/data2/fini-data/training/training.csv.gz
```

The command also writes a manifest JSON file next to the output by default so the sampled training set can be reproduced later.

## Train A Baseline Model

The current trainer is a CPU-only baseline for validation and experimentation; ROCm-optimized neural network training is not implemented yet.

The trainer consumes coalesced CSV or CSV.gz files that share the normalized export schema:

- a mixed dataset containing weak negatives and unknown rows
- optionally, a suspicious dataset containing positive rows

If both mixed and suspicious inputs are provided, the training flow builds license-scoped fixed windows, drops exact duplicate rows within each window, aggregates cheap lexical and temporal features, and fits a hashed logistic-regression baseline.

If only the mixed dataset is provided, the trainer switches to a mixed-only anomaly baseline using the same window features and a CPU isolation-forest model.

```bash
.venv/bin/python -m r2_exporter.cli train \
  --mixed-input-path /mnt/data2/fini-data/training/mixed.csv.gz \
  --suspicious-input-path /mnt/data2/fini-data/training/suspicious.csv.gz \
  --output-dir /mnt/data2/fini-data/model-runs
```

Mixed-only training is also supported:

```bash
.venv/bin/python -m r2_exporter.cli train \
  --mixed-input-path /mnt/data2/fini-data/training/mixed.csv.gz \
  --output-dir /mnt/data2/fini-data/model-runs
```

Each training run writes a timestamped directory under the configured output root with these files:

- `config.json`
- `metrics.json`
- `manifest.json`
- `model.pkl`

If the optional training dependency is not installed, install it with:

```bash
.venv/bin/python -m pip install -e '.[train]'
```

### Output Layout

Output is written as gzip-compressed CSV partitions:

```text
output/
  serverId=2227/
    part-00001.csv.gz
```

The event name is preserved in the CSV row itself, while the filesystem partitioning is kept at the server level only.

When write sharding is enabled, a single server directory can contain multiple shard files such as `part-00-00001.csv.gz` and `part-01-00001.csv.gz`.

### Resume Semantics

Checkpoint state is stored in SQLite. The exporter only advances the checkpoint after a key is finalized, so interrupted runs can resume from the last committed object. Failed keys are recorded in the `failed_objects` table and in logs instead of aborting the whole run.

## CSV Schema

The exporter currently writes these columns:

- `server_id`
- `event_name`
- `record_name`
- `source`
- `license`
- `timestamp`
- `payload_json`
- `meta_logged_in`
- `meta_is_admin`
- `meta_time_since_initialised`
- `meta_coords_x`
- `meta_coords_y`
- `meta_coords_z`
- `meta_state_json`
- `meta_weapons_json`
- `meta_shots_json`
- `meta_extra_json`
- `source_key`

Nested values that are not part of the stable scalar schema are preserved as JSON strings.

## Testing

```bash
pytest
```
