#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DIST_DIR="${DIST_DIR:-$ROOT_DIR/dist}"
BIN_NAME="${BIN_NAME:-fini-ml-scorer}"
SCORER_BACKEND="${SCORER_BACKEND:-sklearn}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

cd "$ROOT_DIR"

"$PYTHON_BIN" -m pip install -e '.[train,bundle]'
EXCLUDE_MODULES=(
    boto3
    botocore
    s3transfer
    jmespath
    pytest
    IPython
    tkinter
    PIL
    plotly
    matplotlib
    pandas
)

if [[ "$SCORER_BACKEND" == "sklearn" ]]; then
    EXCLUDE_MODULES+=(catboost)
fi

PYINSTALLER_ARGS=(
    -m PyInstaller
    --noconfirm
    --clean
    --onefile
    --strip
    --optimize 2
    --name "$BIN_NAME"
    --distpath "$DIST_DIR"
    --hidden-import sklearn
    --hidden-import scipy
    --collect-submodules sklearn
    --collect-submodules scipy
    "$ROOT_DIR/src/fini_ml/score_cli.py"
)

for module in "${EXCLUDE_MODULES[@]}"; do
    PYINSTALLER_ARGS+=(--exclude-module "$module")
done

"$PYTHON_BIN" "${PYINSTALLER_ARGS[@]}"

echo "built executable: $DIST_DIR/$BIN_NAME"
echo "usage: $DIST_DIR/$BIN_NAME score-event --model-path models/<run>/model.pkl --input-path payload.json --pretty"