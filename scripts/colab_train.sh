#!/usr/bin/env bash
# Pretrain Aether Nano 1 on a Colab GPU (A100 by default), using the Colab CLI (`colab`).
#
#   scripts/colab_train.sh                 # A100, batch 8 x 4
#   scripts/colab_train.sh A100 8 4        # GPU, batch size, gradient accumulation steps
#   scripts/colab_train.sh --attach        # reconnect to a run that is already training
#
# What it does:
#   1. starts a VM, uploads the code and the prepared data (in pieces, checked afterwards)
#   2. if checkpoints/nano-... already holds a run (from the Mac or an earlier Colab session),
#      uploads it too and continues it with --resume
#   3. trains in the background on the VM and shows the log here every minute
#   4. downloads every new checkpoint (every 1000 steps) into checkpoints/nano-... on this Mac
#
# Ctrl+C pauses: training on the VM saves, the checkpoint comes down, and the VM is released.
# If the VM disappears (Colab ends long sessions), run the same command again: it continues
# from the last checkpoint that reached the Mac. The Mac only has to stay online, it does no
# heavy work. The settings below must stay the same for every part of one run (train.py
# refuses to resume otherwise), and they match the Mac command in the README, so a run can
# move between the Mac and Colab. (AETHER_TRAIN_ARGS, AETHER_DATA_DIR, AETHER_CHECKPOINT and
# AETHER_POLL_SECONDS override the defaults, which is how the script is tested on a tiny model.)
#
# Colab ends a runtime after about 24 hours. The script notices, says so and stops; the same
# command (without --attach) then starts a new VM and continues from the last checkpoint.
#
# --attach is for when this script stopped but training on the VM didn't (the terminal was
# closed, the script was killed, the Mac went to sleep and a call hung): it only fetches
# the log and the checkpoints again, without a new VM, uploads or a restart.
#
# Keep the Mac awake and the lid open while it runs. The script stops idle sleep itself,
# but closing the lid still puts the Mac to sleep, and then no checkpoint comes down.
set -euo pipefail

ATTACH=0
if [[ "${1:-}" == "--attach" ]]; then
    ATTACH=1
    shift
fi

# log in once first with: colab --auth oauth2 sessions  (opens the browser)
COLAB=(colab --auth oauth2)
GPU="${1:-A100}"
BATCH_SIZE="${2:-8}"
ACCUM_STEPS="${3:-4}"
for value in "$BATCH_SIZE" "$ACCUM_STEPS"; do
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "batch size and accumulation steps must be whole numbers" >&2; exit 1; }
done
TRAIN_ARGS="${AETHER_TRAIN_ARGS:---preset nano-1 --batch-size $BATCH_SIZE --grad-accum-steps $ACCUM_STEPS \
--num-steps 50000 --warmup-steps 2000 --learning-rate 6e-4 --min-learning-rate 6e-5 \
--eval-every 1000 --save-every 1000}"

DATA_DIR="${AETHER_DATA_DIR:-data/processed/nano1_mix_bpe16384}"
LOCAL_CHECKPOINT="${AETHER_CHECKPOINT:-checkpoints/nano-bpe16384-d768-l12-c1024}"
CHECKPOINT_FILES="weights.safetensors tokenizer.json config.json training_state.safetensors training_state.json"
DATA_FILES="train.bin validation.bin tokenizer.json meta.json"
SESSION="aether-train"
POLL_SECONDS="${AETHER_POLL_SECONDS:-60}"
WORK_DIR="$(mktemp -d)"
VM_READY=0
PAUSING=0

log() { echo "== $*"; }

if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -is -w $$ >/dev/null 2>&1 &
fi

cleanup() {
    if [[ "$VM_READY" == 1 ]]; then
        log "releasing the VM"
        "${COLAB[@]}" stop -s "$SESSION" >/dev/null 2>&1 || true
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

# run a Python cell on the VM, print its output (retries a few times, connections drop)
vm_python() {
    local code="$1" attempt
    for attempt in 1 2 3; do
        if printf '%s\n' "$code" | timeout 600 "${COLAB[@]}" exec -s "$SESSION" --timeout 300 2>/dev/null; then
            return 0
        fi
        echo "  (a call to the VM failed or timed out, attempt $attempt of 3)" >&2
        sleep 10
    done
    return 1
}

# a fresh VM sometimes doesn't answer its first call (the call just hangs). Ask with short
# time limits instead, restart the kernel when it stays silent, and give up after about 15 minutes.
wait_for_vm() {
    local attempt
    for attempt in 1 2 3 4 5 6; do
        if printf 'print("ready")\n' | timeout "${AETHER_READY_TIMEOUT:-150}" "${COLAB[@]}" exec -s "$SESSION" --timeout 90 2>/dev/null | grep -q '^ready'; then
            echo "  the VM answers"
            return 0
        fi
        echo "  the VM doesn't answer yet (try $attempt of 6)"
        if (( attempt % 2 == 0 )); then
            echo "  restarting its kernel"
            timeout 120 "${COLAB[@]}" restart-kernel -s "$SESSION" >/dev/null 2>&1 || true
        fi
        sleep 15
    done
    echo "the new VM never answered; it is released now, run the same command again" >&2
    return 1
}

upload_with_retry() {
    local local_path="$1" remote_path="$2" attempt
    for attempt in 1 2 3 4 5; do
        if timeout 1800 "${COLAB[@]}" upload -s "$SESSION" "$local_path" "$remote_path" >/dev/null 2>&1; then
            return 0
        fi
        echo "  upload of $(basename "$local_path") failed (attempt $attempt), retrying"
        sleep 10
    done
    echo "could not upload $local_path" >&2
    return 1
}

download_with_retry() {
    local remote_path="$1" local_path="$2" attempt
    for attempt in 1 2 3 4 5; do
        if timeout 1800 "${COLAB[@]}" download -s "$SESSION" "$remote_path" "$local_path" >/dev/null 2>&1; then
            return 0
        fi
        sleep 10
    done
    return 1
}

# upload a big file in 50 MB pieces (a failed piece is retried on its own), put it back
# together on the VM and compare checksums, so a broken upload is never trained on.
# Colab's upload endpoint rejects bigger requests (tested: 50 MB works, 100 MB fails).
upload_big_file() {
    local local_path="$1" remote_path="$2" name parts part expected actual
    name="$(basename "$local_path")"
    parts="$WORK_DIR/parts_$name"
    mkdir -p "$parts"
    split -b 50m "$local_path" "$parts/$name.part."
    for part in "$parts"/*; do
        upload_with_retry "$part" "/content/upload/$(basename "$part")"
    done
    expected="$(shasum -a 256 "$local_path" | cut -d' ' -f1)"
    actual="$(vm_python "import hashlib, glob, os, shutil
os.makedirs(os.path.dirname('$remote_path'), exist_ok=True)
with open('$remote_path', 'wb') as joined:
    for part in sorted(glob.glob('/content/upload/$name.part.*')):
        with open(part, 'rb') as piece:
            shutil.copyfileobj(piece, joined)
        os.remove(part)
digest = hashlib.sha256()
with open('$remote_path', 'rb') as check:
    for block in iter(lambda: check.read(1 << 24), b''):
        digest.update(block)
print('sha256=' + digest.hexdigest())" | grep '^sha256=' | cut -d= -f2)"
    rm -rf "$parts"
    if [[ "$actual" != "$expected" ]]; then
        echo "checksum of $name on the VM doesn't match, stopping" >&2
        return 1
    fi
    echo "  $name uploaded and checked"
}

# copy the newest checkpoint aside on the VM (so training can't change it mid-download),
# download every file into a temporary folder, and only then replace the local checkpoint
download_checkpoint() {
    local step="$1" file
    vm_python "import shutil
shutil.rmtree('/content/snapshot', ignore_errors=True)
shutil.copytree('/content/checkpoint', '/content/snapshot')
print('snapshot ready')" >/dev/null || {
        echo "  couldn't copy the checkpoint of step $step on the VM, will try again at the next poll"
        return 1
    }
    rm -rf "$WORK_DIR/incoming"
    mkdir -p "$WORK_DIR/incoming"
    for file in $CHECKPOINT_FILES; do
        download_with_retry "/content/snapshot/$file" "$WORK_DIR/incoming/$file" || {
            echo "  couldn't download the checkpoint of step $step this time, will try at the next one"
            return 1
        }
    done
    mkdir -p "$(dirname "$LOCAL_CHECKPOINT")"
    rm -rf "$LOCAL_CHECKPOINT.previous"
    [[ -d "$LOCAL_CHECKPOINT" ]] && mv "$LOCAL_CHECKPOINT" "$LOCAL_CHECKPOINT.previous"
    mv "$WORK_DIR/incoming" "$LOCAL_CHECKPOINT"
    rm -rf "$LOCAL_CHECKPOINT.previous"
    echo "  checkpoint of step $step saved to $LOCAL_CHECKPOINT"
}

# Ctrl+C: let train.py save (it does that on Ctrl+C), bring the checkpoint home, then release
pause() {
    [[ "$PAUSING" == 1 ]] && exit 130  # a second Ctrl+C: give up waiting
    PAUSING=1
    if [[ "$VM_READY" != 1 ]]; then
        exit 130
    fi
    log "pausing: asking training on the VM to save (Ctrl+C again to skip this)"
    vm_python "import os, signal
os.killpg(int(open('/content/train.pid').read()), signal.SIGINT)
print('sent')" >/dev/null || true
    local waited=0
    while (( waited < 600 )); do
        sleep 15
        waited=$((waited + 15))
        if vm_python "import os; print('done' if os.path.exists('/content/train.done') else 'running')" | grep -q '^done'; then
            break
        fi
    done
    local step
    step="$(vm_python "import json; print(json.load(open('/content/checkpoint/training_state.json'))['next_step'])" | tail -1 || true)"
    download_checkpoint "$step" || true
    log "paused at step $step, run the same command to continue"
    exit 0
}
trap pause INT

# ---------------------------------------------------------------------------------------
for file in $DATA_FILES; do
    [[ -f "$DATA_DIR/$file" ]] || { echo "missing $DATA_DIR/$file, prepare the data first (see README)" >&2; exit 1; }
done
local_step() {
    python3 -c "import json; print(json.load(open('$LOCAL_CHECKPOINT/training_state.json'))['next_step'])" 2>/dev/null || echo -1
}

if [[ "$ATTACH" == 1 ]]; then
    log "reconnecting to the training run in session $SESSION"
    # `colab status` exits with 0 even for a session that doesn't exist, so read what it says
    STATUS="$(timeout 120 "${COLAB[@]}" status -s "$SESSION" 2>&1 || true)"
    if [[ "$STATUS" == *"not found"* || "$STATUS" != *"Hardware:"* ]]; then
        echo "no session $SESSION is running, so there is nothing to attach to." >&2
        echo "start a new run from the checkpoint on the Mac (step $(local_step)) with:" >&2
        echo "  scripts/colab_train.sh L4 4 8" >&2
        exit 1
    fi
    VM_READY=1
    # for the restart hint below: the GPU of this session and the batch settings of the run
    [[ "$STATUS" =~ Hardware:\ ([A-Za-z0-9]+) ]] && GPU="${BASH_REMATCH[1]}"
    read -r BATCH_SIZE ACCUM_STEPS < <(python3 -c "import json; s = json.load(open('$LOCAL_CHECKPOINT/training_state.json'))['settings']; print(s['batch_size'], s['grad_accum_steps'])" 2>/dev/null || echo "$BATCH_SIZE $ACCUM_STEPS")
else
RESUME=""
if [[ -f "$LOCAL_CHECKPOINT/training_state.json" ]]; then
    RESUME="--resume"
    log "continuing the run in $LOCAL_CHECKPOINT (step $(python3 -c "import json; print(json.load(open('$LOCAL_CHECKPOINT/training_state.json'))['next_step'])"))"
else
    log "starting a new run"
fi

log "starting a $GPU runtime"
"${COLAB[@]}" new -s "$SESSION" --gpu "$GPU"
VM_READY=1

log "waiting until the VM answers"
wait_for_vm
vm_python "import os; os.makedirs('/content/upload', exist_ok=True); print('ready')" >/dev/null

log "uploading the code"
export COPYFILE_DISABLE=1  # no Apple metadata in the archive (Linux tar warns about it)
tar czf "$WORK_DIR/aether_code.tgz" --no-xattrs --exclude __pycache__ aether
upload_with_retry "$WORK_DIR/aether_code.tgz" /content/aether_code.tgz
vm_python "import subprocess; subprocess.run(['tar', 'xzf', 'aether_code.tgz'], cwd='/content', check=True); print('code unpacked')"

log "uploading the data (about 1.7 GB, this takes a while)"
for file in $DATA_FILES; do
    upload_big_file "$DATA_DIR/$file" "/content/data/$file"
done
if [[ -n "$RESUME" ]]; then
    log "uploading the checkpoint to continue from"
    for file in $CHECKPOINT_FILES; do
        upload_big_file "$LOCAL_CHECKPOINT/$file" "/content/checkpoint/$file"
    done
fi

log "installing MLX for CUDA"
"${COLAB[@]}" install -s "$SESSION" "mlx[cuda]" numpy

log "starting training in the background"
# TRAIN_ARGS and RESUME are fixed strings from this script, never user text
vm_python "import subprocess
command = (
    'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; '
    'python -u -m aether.train --data-dir /content/data --checkpoint-dir /content/checkpoint '
    '$TRAIN_ARGS $RESUME; '
    'echo exit_code=\$?; touch /content/train.done'
)
process = subprocess.Popen(['bash', '-c', command], cwd='/content', stdout=open('/content/train.log', 'a'),
                           stderr=subprocess.STDOUT, start_new_session=True)
open('/content/train.pid', 'w').write(str(process.pid))
print('training started')"
fi

log "log (every $POLL_SECONDS seconds; Ctrl+C pauses and saves)"
SHOWN=0
LAST_DOWNLOADED=-1
if [[ "$ATTACH" == 1 ]]; then
    LAST_DOWNLOADED="$(local_step)"  # only checkpoints newer than the one on the Mac
fi
FAILED_POLLS=0
while true; do
    # only the sleep itself is timed: a slow download or a slow call is not the Mac sleeping
    BEFORE_SLEEP=$(date +%s)
    sleep "$POLL_SECONDS"
    SLEPT=$(( $(date +%s) - BEFORE_SLEEP ))
    if (( SLEPT > POLL_SECONDS + 120 )); then
        echo "  (the Mac was asleep for about $(( SLEPT / 60 )) minutes, catching up)"
    fi
    if ! OUTPUT="$(vm_python "import os, re
lines = open('/content/train.log').read().splitlines() if os.path.exists('/content/train.log') else []
print('\n'.join(lines[$SHOWN:]))
saved = [int(m.group(1)) for m in (re.search(r'saved after step (\d+)', line) for line in lines) if m]
print(f'@@lines={len(lines)} saved={saved[-1] if saved else -1} done={os.path.exists(\"/content/train.done\")}')")"; then
        FAILED_POLLS=$((FAILED_POLLS + 1))
        echo "  (couldn't reach the VM, attempt $FAILED_POLLS)"
        # Colab ends a runtime after about 24 hours; then the session is simply gone
        # only a clear "not found" counts: a status call that is merely slow says nothing
        # (the output is kept first: with pipefail, a failing status would hide grep's match)
        STATUS_OUTPUT="$(timeout 120 "${COLAB[@]}" status -s "$SESSION" 2>&1 || true)"
        if [[ "$STATUS_OUTPUT" == *"not found"* ]]; then
            VM_READY=0
            log "the session $SESSION is gone (Colab ends runtimes after about 24 hours)."
            log "the Mac has the checkpoint of step $(local_step). Start again without --attach to continue from it:"
            log "  scripts/colab_train.sh $GPU $BATCH_SIZE $ACCUM_STEPS"
            exit 1
        fi
        if (( FAILED_POLLS >= 10 )); then
            log "the VM seems to be gone. Run this script again to continue from the last checkpoint on the Mac."
            exit 1
        fi
        continue
    fi
    FAILED_POLLS=0
    echo "$OUTPUT" | grep -v '^@@lines=' | grep -v '^$' || true
    STATUS_LINE="$(echo "$OUTPUT" | grep '^@@lines=' | tail -1 || true)"
    if [[ "$STATUS_LINE" =~ lines=([0-9]+)\ saved=(-?[0-9]+)\ done=(True|False) ]]; then
        SHOWN="${BASH_REMATCH[1]}"
        SAVED="${BASH_REMATCH[2]}"
        DONE="${BASH_REMATCH[3]}"
        if (( SAVED > LAST_DOWNLOADED )); then
            download_checkpoint "$SAVED" && LAST_DOWNLOADED="$SAVED"
        fi
        if [[ "$DONE" == "True" ]]; then
            log "training finished"
            break
        fi
    fi
done
