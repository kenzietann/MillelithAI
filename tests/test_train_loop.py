import json
import sys
import tempfile
import textwrap
from pathlib import Path

from aether.train_loop import main, next_step, pieces, without_option

# the step arithmetic: always to the next multiple, or the end
assert pieces(0, 1000, 140000) == 1000
assert pieces(8666, 1000, 140000) == 334
assert pieces(9000, 1000, 140000) == 1000
assert pieces(139500, 1000, 140000) == 500
assert without_option(["--a", "1", "--init-from", "x", "--b", "2"], "--init-from") == ["--a", "1", "--b", "2"]
print("each piece ends on a multiple of the interval")

with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    checkpoint = temp / "checkpoint"
    log = temp / "calls.log"
    # a fake trainer: continues from the checkpoint's step, stops after --stop-after-steps, saves
    (temp / "fake_trainer.py").write_text(textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        args = sys.argv[1:]
        def option(name): return args[args.index(name) + 1]
        checkpoint = Path(option("--checkpoint-dir"))
        step = json.loads((checkpoint / "training_state.json").read_text())["next_step"] if "--resume" in args else 0
        stop = int(option("--stop-after-steps"))
        with open({str(log)!r}, "a") as file:
            file.write(f"start={{step}} stop_after={{stop}} resume={{'--resume' in args}} init={{'--init-from' in args}}\\n")
        if option("--model") == "crash":
            sys.exit(3)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "training_state.json").write_text(json.dumps({{"next_step": step + stop}}))
    """))
    base = ["--every", "1000", "--trainer-command", f"{sys.executable} {temp / 'fake_trainer.py'}", "--",
            "--model", "ok", "--checkpoint-dir", str(checkpoint), "--num-steps", "3500", "--init-from", "weights"]
    assert main(base) == 0
    calls = log.read_text().splitlines()
    assert calls == [
        "start=0 stop_after=1000 resume=False init=True",      # the first piece starts as asked
        "start=1000 stop_after=1000 resume=True init=False",   # the next ones continue the checkpoint
        "start=2000 stop_after=1000 resume=True init=False",
        "start=3000 stop_after=500 resume=True init=False",    # the last piece ends at the final step
    ], calls
    assert next_step(checkpoint) == 3500
    assert main(base) == 0 and len(log.read_text().splitlines()) == 4  # nothing left to do
    print("the trainer is restarted at every boundary and the run ends at the last step")

    # a crash stops the loop with the trainer's exit code, no endless retries
    log.write_text("")
    (checkpoint / "training_state.json").unlink()
    crash = list(base)
    crash[crash.index("ok")] = "crash"
    assert main(crash) == 3
    assert len(log.read_text().splitlines()) == 1
    print("a failing trainer stops the loop")
