#!/usr/bin/env bash
# TypeScript, frameworks and fill-in-the-middle benchmarks for several models, one after the other
# (the Mac GPU runs one model at a time). Logs go to logs/bench_<test>_<model>.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FW="${AETHER_FW_DIR:?set AETHER_FW_DIR to the folder with the npm packages}"
for model in "$@"; do
    [[ -f "checkpoints/$model/weights.safetensors" ]] || { echo "== $model: no weights yet, skipping"; continue; }
    echo "== $model: TypeScript $(date +%H:%M)"
    $PY -u -m scripts.bench_ts --checkpoint "checkpoints/$model" --samples 3 > "logs/bench_ts_$model.log" 2>&1
    echo "== $model: frameworks $(date +%H:%M)"
    $PY -u -m scripts.bench_ts_frameworks --checkpoint "checkpoints/$model" --workdir "$FW" --samples 3 > "logs/bench_fw_$model.log" 2>&1
    echo "== $model: fill-in-the-middle $(date +%H:%M)"
    $PY -u -m scripts.bench_ts_fim --checkpoint "checkpoints/$model" --samples 3 > "logs/bench_fim_$model.log" 2>&1
    echo "== $model: done $(date +%H:%M)"
done
echo "== all benchmarks done $(date +%H:%M)"
