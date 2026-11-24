#!/bin/bash
# Compare a few learning rates briefly, then train the 42M model with the best one.
# Meant to run unattended overnight.
#
#   caffeinate -i bash scripts/sweep_then_train.sh          # first night: sweep, then train
#   caffeinate -i bash scripts/sweep_then_train.sh resume   # next nights: continue the same run
#
# Every setting below can be overridden with an environment variable, for example
#   STOP_AFTER=50000 caffeinate -i bash scripts/sweep_then_train.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-data/processed/fineweb_edu_3gb_bpe4096}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/bpe4096-d512-l12-c128}"
LOG_DIR="${LOG_DIR:-logs}"
EMBEDDING_SIZE="${EMBEDDING_SIZE:-512}"
NUM_LAYERS="${NUM_LAYERS:-12}"
NUM_HEADS="${NUM_HEADS:-8}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-128}"
LEARNING_RATES="${LEARNING_RATES:-1.5e-4 3e-4 6e-4}"
STEPS_PER_RUN="${STEPS_PER_RUN:-1500}"
NUM_STEPS="${NUM_STEPS:-205000}"       # about one pass over 800 million training tokens
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
STOP_AFTER="${STOP_AFTER:-100000}"     # steps per session, about 6 to 7 hours
EVAL_EVERY="${EVAL_EVERY:-5000}"
SAVE_EVERY="${SAVE_EVERY:-5000}"

mkdir -p "$LOG_DIR"
MODEL_FLAGS="--embedding-size $EMBEDDING_SIZE --num-layers $NUM_LAYERS --num-heads $NUM_HEADS --context-length $CONTEXT_LENGTH"

if [ "${1:-}" = "resume" ] || [ "${1:-}" = "--resume" ]; then
    # a resumed run has to use exactly the learning rate it started with, it is stored in the checkpoint
    BEST=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['settings']['learning_rate'])" "$CHECKPOINT_DIR/training_state.json")
    echo "resuming with learning rate $BEST"
    python -m aether.train --data-dir "$DATA_DIR" $MODEL_FLAGS --num-steps "$NUM_STEPS" \
        --warmup-steps "$WARMUP_STEPS" --eval-every "$EVAL_EVERY" --save-every "$SAVE_EVERY" --learning-rate "$BEST" \
        --checkpoint-dir "$CHECKPOINT_DIR" --resume --stop-after-steps "$STOP_AFTER" 2>&1 | tee -a "$LOG_DIR/train.log"
    exit 0
fi

# starting over would replace the saved run, so only do it on purpose
if [ -f "$CHECKPOINT_DIR/training_state.json" ] && [ -z "${FORCE_FRESH:-}" ]; then
    echo "error: $CHECKPOINT_DIR already holds a training run." >&2
    echo "  to continue it:  bash scripts/sweep_then_train.sh resume" >&2
    echo "  to start over:   FORCE_FRESH=1 bash scripts/sweep_then_train.sh" >&2
    exit 1
fi
OVERWRITE_FLAG=""
if [ -n "${FORCE_FRESH:-}" ]; then
    OVERWRITE_FLAG="--overwrite"
fi

# shellcheck disable=SC2086  # the flag lists are meant to be split into separate arguments
python -m scripts.lr_sweep --data-dir "$DATA_DIR" $MODEL_FLAGS --learning-rates $LEARNING_RATES \
    --steps-per-run "$STEPS_PER_RUN" 2>&1 | tee "$LOG_DIR/sweep.log"

# the lines look like "lr 0.0003   val loss 1.234  (350s)": the lowest loss wins
BEST=$(grep "val loss" "$LOG_DIR/sweep.log" | sort -k5 -n | head -1 | awk '{print $2}')
if [ -z "$BEST" ]; then
    echo "the sweep produced no result, not starting the training" >&2
    exit 1
fi
echo "best learning rate: $BEST" | tee -a "$LOG_DIR/sweep.log"

python -m aether.train --data-dir "$DATA_DIR" $MODEL_FLAGS --num-steps "$NUM_STEPS" \
    --warmup-steps "$WARMUP_STEPS" --eval-every "$EVAL_EVERY" --save-every "$SAVE_EVERY" --learning-rate "$BEST" \
    --checkpoint-dir "$CHECKPOINT_DIR" $OVERWRITE_FLAG --stop-after-steps "$STOP_AFTER" 2>&1 | tee "$LOG_DIR/train.log"
