import json
import shutil
import tempfile
from pathlib import Path

from aether.colab_supervisor import CHECKPOINT_FILES, build_mirror
from scripts.pull_checkpoint import REMOTE_MIRROR, local_step, pull_once


def write_checkpoint(folder, step, size):
    folder.mkdir(parents=True, exist_ok=True)
    for name in CHECKPOINT_FILES:
        (folder / name).write_bytes((f"{name}@{step}|" * size).encode())
    (folder / "training_state.json").write_text(json.dumps({"next_step": step, "settings": {}}))


with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    vm_mirror = temp / "vm" / "mirror"

    def fake_fetch(remote, local):
        """The 'VM' is a folder on this disk; the remote path maps into it."""
        source = vm_mirror / remote.removeprefix(REMOTE_MIRROR + "/")
        if not source.exists():
            return False
        shutil.copyfile(source, local)
        return True

    destination, work = temp / "mac" / "checkpoint", temp / "work"
    logs = []

    # nothing offered yet
    assert pull_once(fake_fetch, destination, work, logs.append) is None

    # the VM offers step 1000, in small pieces; the Mac gets all of it, exactly
    write_checkpoint(temp / "src1", 1000, 50)
    build_mirror(temp / "src1", vm_mirror, piece_bytes=100)
    assert len(list((vm_mirror / "step-1000").glob("weights.safetensors.part*"))) > 1
    assert pull_once(fake_fetch, destination, work, logs.append) == 1000
    assert local_step(destination) == 1000
    assert (destination / "weights.safetensors").read_bytes() == (temp / "src1" / "weights.safetensors").read_bytes()
    print("a checkpoint arrives on the Mac piece by piece and identical")

    # asked again with nothing new: nothing is downloaded
    assert pull_once(fake_fetch, destination, work, logs.append) is None

    # a damaged piece is caught, the Mac keeps the good checkpoint
    write_checkpoint(temp / "src2", 2000, 50)
    build_mirror(temp / "src2", vm_mirror, piece_bytes=100)
    damaged = next((vm_mirror / "step-2000").glob("weights.safetensors.part0001"))
    damaged.write_bytes(b"damaged on the way")
    assert pull_once(fake_fetch, destination, work, logs.append) is None
    assert local_step(destination) == 1000
    assert not (temp / "mac" / "checkpoint.incoming").exists()
    print("a damaged download is refused and the old checkpoint stays")

    # the VM rebuilds it properly; the Mac now takes it, and the step before is cleaned up on the VM
    build_mirror(temp / "src2", vm_mirror, piece_bytes=100)
    assert pull_once(fake_fetch, destination, work, logs.append) == 2000
    assert local_step(destination) == 2000
    assert not (temp / "mac" / "checkpoint.previous").exists()

    # a milestone step keeps the model on its own
    write_checkpoint(temp / "src3", 10000, 50)
    build_mirror(temp / "src3", vm_mirror, piece_bytes=100)
    assert pull_once(fake_fetch, destination, work, logs.append) == 10000
    milestone = temp / "mac" / "checkpoint-milestones" / "step-10000"
    assert (milestone / "weights.safetensors").exists() and not (milestone / "training_state.safetensors").exists()
    steps = sorted(folder.name for folder in vm_mirror.glob("step-*"))
    assert steps == ["step-10000", "step-2000"], steps  # only the newest two stay on the VM
    print("milestones keep the model alone; the VM keeps only the newest two")
