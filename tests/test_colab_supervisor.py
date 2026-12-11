import json
import sys
import tempfile
import textwrap
from pathlib import Path

from aether.colab_supervisor import (
    CHECKPOINT_FILES,
    fetch_data,
    health_report,
    record_health,
    latest_saved_step,
    saved_batch_plan,
    sha256_of,
    supervise,
    sync_checkpoint,
)


def write_checkpoint(folder, step, batch=4, accumulation=8):
    folder.mkdir(parents=True, exist_ok=True)
    for name in CHECKPOINT_FILES:
        (folder / name).write_text(f"{name} at step {step}")
    (folder / "training_state.json").write_text(
        json.dumps({"next_step": step, "settings": {"batch_size": batch, "grad_accum_steps": accumulation}})
    )


with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)

    # --- the log: the newest saved step wins, no log means -1 ---
    log_path = temp / "train.log"
    assert latest_saved_step(log_path) == -1
    log_path.write_text("step 0: ...\n  saved after step 1000 to x\nstep 1000: ...\n  saved after step 2000 to x\n")
    assert latest_saved_step(log_path) == 2000
    print("the supervisor reads the saved step from the log")

    # --- syncing keeps one complete checkpoint on Drive, and replaces it when a newer one arrives ---
    local, drive = temp / "local_checkpoint", temp / "drive" / "checkpoint"
    write_checkpoint(local, 1000)
    sync_checkpoint(local, drive, temp / "snapshot")
    assert json.loads((drive / "training_state.json").read_text())["next_step"] == 1000
    write_checkpoint(local, 2000)
    sync_checkpoint(local, drive, temp / "snapshot")
    assert (drive / "weights.safetensors").read_text() == "weights.safetensors at step 2000"
    assert not (temp / "drive" / "checkpoint.previous").exists() and not (temp / "drive" / "checkpoint.incoming").exists()
    assert not (temp / "snapshot").exists()
    assert saved_batch_plan(drive) == (4, 8)
    print("checkpoints reach Drive whole, newest replaces oldest")

    # --- data: copied from Drive, checked against the stored checksums, a bad copy stops the run ---
    drive_data, local_data = temp / "drive" / "data", temp / "vm_data"
    drive_data.mkdir(parents=True)
    names = ["train.bin", "validation.bin", "tokenizer.json", "meta.json"]
    for name in names:
        (drive_data / name).write_text(f"contents of {name}")
    (drive_data / "sha256.json").write_text(json.dumps({name: sha256_of(drive_data / name) for name in names}))
    fetch_data(drive_data, local_data)
    assert (local_data / "train.bin").read_text() == "contents of train.bin"
    fetch_data(drive_data, local_data)  # second time: already there
    (drive_data / "train.bin").write_text("damaged on the way")
    (local_data / "train.bin").unlink()
    try:
        fetch_data(drive_data, local_data)
        raise AssertionError("a damaged copy must be refused")
    except SystemExit:
        pass
    print("data is verified before training")

    # --- the whole thing with a fake trainer: saves at steps 1000 and 2000, then exits ---
    fake = temp / "fake_train.py"
    fake.write_text(textwrap.dedent("""
        import json, sys
        from pathlib import Path
        args = sys.argv[1:]
        checkpoint = Path(args[args.index("--checkpoint-dir") + 1])
        batch = int(args[args.index("--batch-size") + 1])
        accumulation = int(args[args.index("--grad-accum-steps") + 1])
        names = ["weights.safetensors", "tokenizer.json", "config.json", "training_state.safetensors", "training_state.json"]
        for step in (1000, 2000):
            checkpoint.mkdir(parents=True, exist_ok=True)
            for name in names:
                (checkpoint / name).write_text(f"{name} {step}")
            (checkpoint / "training_state.json").write_text(json.dumps(
                {"next_step": step, "settings": {"batch_size": batch, "grad_accum_steps": accumulation}}))
            print(f"  saved after step {step} to {checkpoint}", flush=True)
        print("resumed" if "--resume" in args else "fresh", flush=True)
    """))
    run_drive, run_local = temp / "run_drive", temp / "run_local"
    code = supervise(run_drive, run_local, f"{sys.executable} {fake}", "", poll_seconds=0.2, status_seconds=0)
    assert code == 0
    assert json.loads((run_drive / "checkpoint" / "training_state.json").read_text())["next_step"] == 2000
    assert json.loads((run_drive / "status.json").read_text())["state"] == "finished"
    assert "fresh" in (run_local / "train.log").read_text()
    # a second session continues from what is on Drive, with the batch plan the checkpoint was made with
    code = supervise(run_drive, temp / "run_local_2", f"{sys.executable} {fake}", "", poll_seconds=0.2, status_seconds=0)
    assert "resumed" in (temp / "run_local_2" / "train.log").read_text()
    print("a fresh run and a resumed run both end with the checkpoint on Drive")

    # --- out of GPU memory at the first batch size: the next smaller one is tried ---
    oom = temp / "oom_train.py"
    oom.write_text(textwrap.dedent("""
        import sys
        args = sys.argv[1:]
        if args[args.index("--batch-size") + 1] == "4":
            print("RuntimeError: out of memory", flush=True)
            sys.exit(1)
        print("trained with batch", args[args.index("--batch-size") + 1], flush=True)
    """))
    code = supervise(temp / "oom_drive", temp / "oom_local", f"{sys.executable} {oom}", "",
                     poll_seconds=0.2, status_seconds=0, plans=[(4, 8), (2, 16)])
    assert code == 0 and "trained with batch 2" in (temp / "oom_local" / "train.log").read_text()
    print("a smaller batch is tried after running out of memory")

    # --- the health record never fails, and keeps its newest lines on Drive ---
    report = health_report("test")
    assert "test" in report and "-- memory:" in report and "-- kernel messages:" in report
    for number in range(3):
        record_health(temp / "health_drive", temp / "health_local", f"entry {number}")
    assert (temp / "health_drive" / "health_log.txt").read_text().count("=== ") == 3
    print("the VM's health is recorded to Drive")
