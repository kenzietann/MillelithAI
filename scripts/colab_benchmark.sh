#!/usr/bin/env bash
# Measure how fast Aether Nano 1 trains on a Colab GPU, using the Colab CLI (`colab`).
#
#   scripts/colab_benchmark.sh T4          # or L4, A100, ...
#   scripts/colab_benchmark.sh A100 8 4    # GPU, batch size, gradient accumulation steps
#
# The effective batch is batch size x accumulation steps (32 sequences for Nano 1). A smaller
# batch with more accumulation needs less GPU memory and trains the same model: a 16 GB T4
# runs out of memory at batch 8, so the default is 4 x 8.
#
# Uploads the code and a 20M-token slice of the data, trains 200 steps with the real
# Nano 1 settings, prints tokens per second, and always releases the VM at the end
# (an idle GPU keeps using compute units).
#
# Training runs in the background on the VM and this script only fetches its log every
# 30 seconds. A long-running `colab exec` dies when the connection drops for a moment; a
# background process doesn't care, and a failed fetch is simply tried again.
set -euo pipefail

# log in once first with: colab --auth oauth2 sessions  (opens the browser)
COLAB=(colab --auth oauth2)
GPU="${1:-T4}"
BATCH_SIZE="${2:-4}"
ACCUM_STEPS="${3:-8}"
for value in "$BATCH_SIZE" "$ACCUM_STEPS"; do
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "batch size and accumulation steps must be whole numbers" >&2; exit 1; }
done
SESSION="aether-bench-$(echo "$GPU" | tr '[:upper:]' '[:lower:]')"
WORK_DIR="$(mktemp -d)"
trap 'echo "== releasing the VM"; "${COLAB[@]}" stop -s "$SESSION" >/dev/null 2>&1 || true; rm -rf "$WORK_DIR"' EXIT

echo "== packing the code and a small slice of the data"
python -m scripts.make_data_slice --output-dir "$WORK_DIR/bench_data"
export COPYFILE_DISABLE=1  # no Apple metadata in the archives (Linux tar warns about it)
tar czf "$WORK_DIR/aether_code.tgz" --no-xattrs --exclude __pycache__ aether
tar czf "$WORK_DIR/bench_data.tgz" --no-xattrs -C "$WORK_DIR" bench_data

echo "== starting a $GPU runtime"
"${COLAB[@]}" new -s "$SESSION" --gpu "$GPU"
"${COLAB[@]}" upload -s "$SESSION" "$WORK_DIR/aether_code.tgz" /content/aether_code.tgz
"${COLAB[@]}" upload -s "$SESSION" "$WORK_DIR/bench_data.tgz" /content/bench_data.tgz
"${COLAB[@]}" install -s "$SESSION" "mlx[cuda]" numpy

echo "== starting 200 training steps in the background (batch $BATCH_SIZE x $ACCUM_STEPS)"
# the two numbers were checked above, so they can be written straight into the cell
"${COLAB[@]}" exec -s "$SESSION" --timeout 300 <<EOF
import subprocess
subprocess.run("tar xzf aether_code.tgz && tar xzf bench_data.tgz", shell=True, cwd="/content", check=True)
command = (
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; "
    "python -u -c \"import mlx.core as mx; print('mlx', mx.__version__, mx.default_device())\"; "
    "python -u -m aether.train --data-dir bench_data --preset nano-1 "
    "--batch-size $BATCH_SIZE --grad-accum-steps $ACCUM_STEPS --num-steps 200 --warmup-steps 20 "
    "--eval-every 50 --save-every 100000 --checkpoint-dir /content/bench_checkpoint; "
    "echo exit_code=\$?; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; "
    "touch /content/train.done"
)
# start_new_session: the training process doesn't belong to the kernel, so it keeps running
# whatever happens to this connection
subprocess.Popen(["bash", "-c", command], cwd="/content", stdout=open("/content/train.log", "w"),
                 stderr=subprocess.STDOUT, start_new_session=True)
print("training started")
EOF

echo "== log (fetched every 30 seconds, Ctrl+C stops and releases the VM)"
SHOWN=0
while true; do
    sleep 30
    # print only the lines that are new since last time
    if OUTPUT="$("${COLAB[@]}" exec -s "$SESSION" --timeout 120 2>/dev/null <<EOF
import os
lines = open("/content/train.log").read().splitlines() if os.path.exists("/content/train.log") else []
print("\n".join(lines[$SHOWN:]))
print(f"@@lines={len(lines)} done={os.path.exists('/content/train.done')}")
EOF
)"; then
        STATUS_LINE="$(echo "$OUTPUT" | grep '^@@lines=' | tail -1 || true)"
        echo "$OUTPUT" | grep -v '^@@lines=' | grep -v '^$' || true
        if [[ "$STATUS_LINE" =~ lines=([0-9]+)\ done=(True|False) ]]; then
            SHOWN="${BASH_REMATCH[1]}"
            [[ "${BASH_REMATCH[2]}" == "True" ]] && break
        fi
    else
        echo "  (couldn't reach the VM this time, trying again)"
    fi
done
echo "== finished"
