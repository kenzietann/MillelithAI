#!/usr/bin/env bash
# Waits for every test run, then writes the final table (data/eval/SUMMARY.md).
#   - the Mac chain (TypeScript, frameworks for rust-a and rust-b, then the long-context test)
#   - the Colab L4 fill-in-the-middle run (log on the ROG)
# If the Colab run is still not finished 30 minutes after the Mac chain, the Mac runs that test itself.
cd "$(dirname "$0")/.."
ROG=kenzietann@100.111.154.37
PY=.venv/bin/python
colab_done() {
    ssh -o BatchMode=yes -o ConnectTimeout=25 "$ROG" 'grep -q "the log is in" ~/code/millelith/ai/logs/colab_fim.log' 2>/dev/null
}
mac_done() { grep -q "long-context done" logs/mac_long_context.log 2>/dev/null; }

while ! mac_done; do sleep 30; done
echo "== mac chain finished $(date +%H:%M)"
waited=0
while ! colab_done && (( waited < 1800 )); do sleep 30; waited=$((waited + 30)); done
if colab_done; then
    rsync -a "$ROG:code/millelith/ai/data/eval/fim_colab.log" data/eval/
    echo "== colab fill-in-the-middle finished $(date +%H:%M)"
else
    echo "== colab did not finish, running fill-in-the-middle on the Mac $(date +%H:%M)"
    : > data/eval/fim_colab.log
    for model in aether-rust-a aether-rust-b; do
        echo "== $model" >> data/eval/fim_colab.log
        $PY -u -m scripts.bench_ts_fim --checkpoint "checkpoints/$model" --samples 3 >> data/eval/fim_colab.log 2>&1
    done
fi
$PY -m scripts.eval_summary > logs/eval_summary.txt
echo "== summary written to data/eval/SUMMARY.md $(date +%H:%M)"
