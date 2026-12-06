"""Local, detached allocation-to-deletion timer. This module never allocates compute.

Arm only at an authorized allocation, with a runtime-specific deletion command that
the operator has verified locally. The command must return nonzero on failure.
No shell is used. A successful timer exit records the command's result, not proof
of remote deletion; confirm deletion in Manage sessions. Keep Chrome connected
and the Mac awake if the deletion command relies on CDP/the Colab frontend.

  python3 src/operator_wall_timer.py arm --allocation-utc <ISO8601-with-offset> \
    --state logs/pilot_d_operator_timer.json --log logs/pilot_d_operator_timer.log \
    -- /absolute/path/to/verified-delete-command <runtime-id>
  python3 src/operator_wall_timer.py status --state logs/pilot_d_operator_timer.json
  python3 src/operator_wall_timer.py disarm --state logs/pilot_d_operator_timer.json --deletion-confirmed

The 3600 s cap is fixed. Arming subtracts time already elapsed since allocation.
The worker survives the invoking shell/agent and polls cancellation under a file
lock. It cannot survive a Mac shutdown, sleep or loss of its deletion transport.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

WALL_CAP_S = 3600
COMMAND_TIMEOUT_S = 60


@contextlib.contextmanager
def locked(state):
    with Path(str(state) + ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def write_state(path, record):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w") as f:
        json.dump(record, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def event(record, name, **fields):
    entry = {"event": name, "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
             "allocation_utc": record["allocation_utc"], "deadline_utc": record["deadline_utc"],
             "cap_s": WALL_CAP_S, **fields}
    with Path(record["log"]).open("a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())


def arm(state, log, allocation_utc, command):
    state, log = Path(state).resolve(), Path(log).resolve()
    allocation = dt.datetime.fromisoformat(allocation_utc.replace("Z", "+00:00"))
    if allocation.utcoffset() is None:
        raise ValueError("allocation time must include its UTC offset")
    now = time.time()
    elapsed = now - allocation.timestamp()
    if not math.isfinite(elapsed) or not 0 <= elapsed < WALL_CAP_S:
        raise ValueError("allocation must be in the past and less than 3600 s ago; delete immediately if the cap has expired")
    if not command or not Path(command[0]).is_absolute() or not os.access(command[0], os.X_OK):
        raise ValueError("supply an absolute executable deletion command after -- (no credentials)")
    state.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    deadline = allocation.timestamp() + WALL_CAP_S
    rec = {"status": "starting", "allocation_utc": allocation.isoformat(), "deadline_epoch": deadline,
           "deadline_utc": dt.datetime.fromtimestamp(deadline, dt.timezone.utc).isoformat(),
           "command": command, "log": str(log)}
    with locked(state):
        # Never overwrite an existing timer, including a fired one: use a new per-allocation state file.
        with state.open("x") as f:
            json.dump(rec, f)
        event(rec, "arming", command=command)
    try:
        with Path(str(state) + ".worker.log").open("a") as output:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_watch", "--state", str(state)],
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=output, start_new_session=True)
        until = time.monotonic() + 5
        while time.monotonic() < until:
            with locked(state):
                current = json.loads(state.read_text())
            if current["status"] in {"armed", "firing", "fired", "failed"}:
                if current["status"] == "failed":
                    raise RuntimeError("timer deletion command failed; delete the runtime immediately")
                return current
            if child.poll() is not None:
                break
            time.sleep(0.02)
        raise RuntimeError("timer did not acknowledge arming; keep Chrome open and delete manually at the cap")
    except BaseException:
        with locked(state):
            current = json.loads(state.read_text())
            event(current, "arm_error")
        raise


def watch(state):
    state = Path(state)
    with locked(state):
        rec = json.loads(state.read_text())
        if rec["status"] != "starting":
            return
        rec.update(status="armed", pid=os.getpid())
        event(rec, "armed", pid=os.getpid(), command=rec["command"])
        write_state(state, rec)
    # Bound by monotonic time as well, so a wall-clock correction cannot extend the cap.
    mono_deadline = time.monotonic() + max(0, rec["deadline_epoch"] - time.time())
    while True:
        with locked(state):
            rec = json.loads(state.read_text())
            if rec["status"] != "armed":
                return
            left = min(rec["deadline_epoch"] - time.time(), mono_deadline - time.monotonic())
            if left <= 0:
                rec["status"] = "firing"
                event(rec, "firing", command=rec["command"])
                write_state(state, rec)
                break
        time.sleep(min(left, 0.25))
    rc, error = None, None
    try:
        proc = subprocess.Popen(rec["command"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            rc = proc.wait(timeout=COMMAND_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            error = "command_timeout"
    except Exception as exc:
        error = type(exc).__name__
    with locked(state):
        rec.update(status="fired" if rc == 0 and error is None else "failed", returncode=rc, error=error)
        event(rec, "result", status=rec["status"], returncode=rc, error=error)
        write_state(state, rec)


def disarm(state):
    state = Path(state)
    with locked(state):
        rec = json.loads(state.read_text())
        if rec["status"] == "firing":
            raise RuntimeError("deletion command is already running; inspect its result")
        event(rec, "disarmed", previous_status=rec["status"], deletion_confirmed=True)
        rec["status"] = "disarmed"
        write_state(state, rec)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    a = sub.add_parser("arm")
    a.add_argument("--state", required=True)
    a.add_argument("--log", required=True)
    a.add_argument("--allocation-utc", required=True)
    a.add_argument("command", nargs=argparse.REMAINDER)
    for action in ("status", "disarm", "_watch"):
        a = sub.add_parser(action)
        a.add_argument("--state", required=True)
        if action == "disarm":
            a.add_argument("--deletion-confirmed", action="store_true", required=True)
    args = ap.parse_args(argv)
    if args.action == "arm":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        result = arm(args.state, args.log, args.allocation_utc, command)
    elif args.action == "_watch":
        watch(args.state)
        return
    elif args.action == "disarm":
        result = disarm(args.state)
    else:
        with locked(args.state):
            result = json.loads(Path(args.state).read_text())
        if result["status"] == "armed":
            try:
                os.kill(result["pid"], 0)
                result["worker_alive"] = True
            except OSError:
                result["worker_alive"] = False
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
