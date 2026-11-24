"""Keeps an eye on a long training run and fixes what can be fixed on its own.

It checks every minute. Handled by itself: the run died (it is restarted, resuming from the last
checkpoint), the run hangs (it is killed and restarted), the Mac lost its caffeinate. Not handled,
the watchdog stops and says why: the loss turned into nan or exploded, the run keeps crashing,
the disk is nearly full. It also stops when the run is finished or the session is complete.

    python -m scripts.watchdog            # watch, runs until it has something to report
    python -m scripts.watchdog --status   # print a short report right now and exit
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STEP_LINE = re.compile(
    r"^step (\d+): train (\S+), val (\S+) \((\S+) bits/char\), lr (\S+), ([\d,]+) tokens/s"
)

EXIT_FINISHED = 0  # the run is done, or the session reached its --stop-after-steps
EXIT_DIVERGED = 3
EXIT_TOO_MANY_RESTARTS = 4
EXIT_DISK_FULL = 5


def parse_args():
    parser = argparse.ArgumentParser(description="Watch a training run and keep it alive")
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--check-every", type=float, default=60, help="seconds between checks")
    parser.add_argument("--stall-minutes-training", type=float, default=75)
    parser.add_argument("--stall-minutes-sweep", type=float, default=45)
    parser.add_argument("--max-restarts", type=int, default=4, help="within 6 hours")
    parser.add_argument("--cpu-window-seconds", type=float, default=600, help="how far back the CPU use is compared")
    parser.add_argument("--min-free-gb", type=float, default=5)
    parser.add_argument("--status", action="store_true", help="print a report and exit")
    parser.add_argument(
        "--pipeline-pattern",
        default=r"(-m (scripts\.lr_sweep|aether\.train)\b|bash scripts/sweep_then_train\.sh)",
        help="regex that matches the command lines of the run (python and the shell script)",
    )
    parser.add_argument("--start-command", default="caffeinate -ims bash scripts/sweep_then_train.sh")
    parser.add_argument("--resume-command", default="caffeinate -ims bash scripts/sweep_then_train.sh resume")
    parser.add_argument("--checkpoint-dir", default="checkpoints/bpe4096-d512-l12-c128")
    return parser.parse_args()


class Watchdog:
    def __init__(self, args):
        self.args = args
        self.repo = args.repo
        self.log_dir = self.repo / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self.train_log = self.log_dir / "train.log"
        self.sweep_log = self.log_dir / "sweep.log"
        self.restarts = []
        self.last_tick = time.time()
        self.cpu_mark = (time.time(), 0.0)
        self.last_status_report = 0.0
        self.best_validation = None
        self.start_time = time.time()

    # --- small helpers -------------------------------------------------------------------

    def say(self, message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
        print(line, flush=True)
        with open(self.log_dir / "watchdog.log", "a") as log_file:
            log_file.write(line + "\n")

    def run_processes(self):
        """The processes of the run, as (pid, command, cpu seconds). Not the watchdog itself."""
        output = subprocess.run(["ps", "-wweo", "pid,time,command"], capture_output=True, text=True).stdout
        found = []
        for line in output.splitlines()[1:]:
            parts = line.split(None, 2)
            if len(parts) < 3:
                continue
            pid, cpu_time, command = int(parts[0]), parts[1], parts[2]
            if pid == os.getpid() or not re.search(self.args.pipeline_pattern, command):
                continue
            if any(word in command for word in ("watchdog", "wakatime", "grep", "ps -eo", "tail ")):
                continue
            found.append((pid, command, cpu_seconds(cpu_time)))
        return found

    def newest_log(self):
        existing = [path for path in (self.train_log, self.sweep_log) if path.exists()]
        return max(existing, key=lambda path: path.stat().st_mtime) if existing else None

    def read_tail(self, path, lines=60):
        if not path or not path.exists():
            return []
        return path.read_text(errors="replace").splitlines()[-lines:]

    def read_training_state(self):
        """What the training log says: the step lines, and whether it finished or stopped."""
        lines = self.read_tail(self.train_log, 400)
        steps = [match.groups() for match in map(STEP_LINE.match, lines) if match]
        return {
            "steps": steps,
            "finished": any(line.startswith("final:") for line in lines[-40:]),
            "stopped": any(line.startswith("stopped at step") for line in lines[-10:]),
            "interrupted": any("interrupted, saving progress" in line for line in lines[-10:]),
        }

    def kill_run(self, sig=signal.SIGTERM):
        for pid, _, _ in self.run_processes():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(3)

    def start_detached(self, command):
        restart_log = open(self.log_dir / "restart.log", "a")
        subprocess.Popen(
            command.split(),
            cwd=self.repo,
            stdout=restart_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # keeps running no matter what happens to the watchdog
        )

    # --- the checks ----------------------------------------------------------------------

    def check_divergence(self, state):
        for step, train, val, bits, *_ in state["steps"]:
            if any(word in f"{train} {val} {bits}".lower() for word in ("nan", "inf")):
                return f"loss became nan or inf at step {step}"
        validations = [float(val) for _, _, val, *_ in state["steps"]]
        if validations:
            self.best_validation = min(validations + ([self.best_validation] if self.best_validation else []))
            if validations[-1] > self.best_validation + 0.5:
                return f"validation loss exploded: {validations[-1]:.2f} vs best {self.best_validation:.2f}"
        return None

    def handle_death(self, state):
        """The run is gone and it did not finish: restart it, unless it keeps happening."""
        now = time.time()
        self.restarts = [t for t in self.restarts if now - t < 6 * 3600]
        reason = " | ".join(line.strip() for line in self.read_tail(self.newest_log(), 6) if line.strip())[:400]
        self.say(f"the run is not running and did not finish. last log lines: {reason}")
        if len(self.restarts) >= self.args.max_restarts:
            self.say(f"already restarted {len(self.restarts)} times in 6 hours, giving up")
            return EXIT_TOO_MANY_RESTARTS
        has_checkpoint = (self.repo / self.args.checkpoint_dir / "training_state.json").exists()
        command = self.args.resume_command if has_checkpoint else self.args.start_command
        self.say(f"restarting ({'resuming from the checkpoint' if has_checkpoint else 'from the beginning'}): {command}")
        self.restarts.append(now)
        self.start_detached(command)
        time.sleep(20)
        return None

    def check_stall(self, processes):
        """Alive but silent for too long and not using the CPU either: it is hung, kill it."""
        now = time.time()
        log = self.newest_log()
        quiet_minutes = (now - log.stat().st_mtime) / 60 if log else (now - self.start_time) / 60
        in_training = self.train_log.exists()
        limit = self.args.stall_minutes_training if in_training else self.args.stall_minutes_sweep

        total_cpu = sum(cpu for _, _, cpu in processes)
        mark_time, mark_cpu = self.cpu_mark
        if now - mark_time >= self.args.cpu_window_seconds:  # how much CPU was used since the last look
            used = total_cpu - mark_cpu
            self.cpu_mark = (now, total_cpu)
            if quiet_minutes > limit and used < 2:
                return f"no log output for {quiet_minutes:.0f} minutes and almost no CPU used ({used:.1f}s in 10 min)"
        return None

    def keep_awake(self, processes):
        """caffeinate stops the Mac from sleeping while the run is alive. Start one if it is gone."""
        listing = subprocess.run(["ps", "-eo", "command"], capture_output=True, text=True).stdout
        if "caffeinate" in listing:
            return
        python_pids = [pid for pid, command, _ in processes if "-m " in command]
        if python_pids:
            self.say("no caffeinate is running, starting one tied to the training process")
            subprocess.Popen(
                ["caffeinate", "-ims", "-w", str(python_pids[0])],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

    def periodic_status(self, processes, state):
        now = time.time()
        if now - self.last_status_report < 600:
            return
        self.last_status_report = now
        phase = "training" if self.train_log.exists() else "learning rate sweep"
        last = state["steps"][-1] if state["steps"] else None
        detail = f"step {last[0]}, val {last[2]} ({last[3]} bits/char), {last[5]} tokens/s" if last else "no step logged yet"
        free_gb = shutil.disk_usage(self.repo).free / 1e9
        self.say(f"alive: {phase}, {len(processes)} processes, {detail}, {free_gb:.0f} GB disk free")

    # --- main loop -----------------------------------------------------------------------

    def run(self):
        self.say("watchdog started")
        while True:
            time.sleep(self.args.check_every)
            now = time.time()
            if now - self.last_tick > 4 * self.args.check_every:
                missed = (now - self.last_tick) / 60
                self.say(f"{missed:.0f} minutes passed since the last check (the Mac was asleep?)")
                self.cpu_mark = (now, self.cpu_mark[1])
            self.last_tick = now

            if shutil.disk_usage(self.repo).free < self.args.min_free_gb * 1e9:
                self.say("disk almost full, stopping the run so the checkpoints don't get corrupted")
                self.kill_run(signal.SIGINT)  # SIGINT lets train.py save before it exits
                return EXIT_DISK_FULL

            state = self.read_training_state()
            problem = self.check_divergence(state)
            if problem:
                self.say(f"DIVERGED: {problem}. Stopping the run (not saving, the weights may be broken).")
                self.kill_run(signal.SIGTERM)
                return EXIT_DIVERGED

            processes = self.run_processes()
            if not processes:
                if state["finished"]:
                    self.say("the run is finished")
                    return EXIT_FINISHED
                if state["stopped"]:
                    self.say("the session reached its --stop-after-steps, progress is saved")
                    return EXIT_FINISHED
                code = self.handle_death(state)
                if code is not None:
                    return code
                continue

            self.keep_awake(processes)
            hung = self.check_stall(processes)
            if hung:
                self.say(f"HUNG: {hung}. Killing it, it will be restarted.")
                self.kill_run(signal.SIGKILL)
                continue
            self.periodic_status(processes, state)


def cpu_seconds(text):
    """'1:02:03.45' or '2:03.45' as seconds."""
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def status_report(watchdog):
    processes = watchdog.run_processes()
    state = watchdog.read_training_state()
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"run processes: {[(pid, command[:60]) for pid, command, _ in processes] or 'none'}")
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()
    print(power[0] if power else "power: unknown", "|", power[1].split(";")[1].strip() if len(power) > 1 and ";" in power[1] else "")
    print(f"disk free: {shutil.disk_usage(watchdog.repo).free / 1e9:.0f} GB")
    print(f"sweep log:\n  " + "\n  ".join(watchdog.read_tail(watchdog.sweep_log, 6)))
    print("last step lines:\n  " + "\n  ".join(" ".join(step) for step in state["steps"][-4:]))
    print(f"finished={state['finished']} stopped={state['stopped']} interrupted={state['interrupted']}")
    problem = watchdog.check_divergence(state)
    print(f"divergence check: {problem or 'ok'}")
    watchdog_log = watchdog.read_tail(watchdog.log_dir / "watchdog.log", 5)
    print("watchdog log:\n  " + "\n  ".join(watchdog_log))


def main():
    args = parse_args()
    watchdog = Watchdog(args)
    if args.status:
        status_report(watchdog)
        return 0
    return watchdog.run()


if __name__ == "__main__":
    sys.exit(main())
