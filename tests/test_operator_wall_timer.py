"""CPU-only timer tests. Deletion commands only create markers in pytest scratch directories."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

import operator_wall_timer as timer


def allocation(remaining):
    return dt.datetime.fromtimestamp(time.time() - timer.WALL_CAP_S + remaining, dt.timezone.utc).isoformat()


def records(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def await_result(state, timeout=5):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        rec = json.loads(state.read_text())
        if rec["status"] in {"fired", "failed"}:
            return rec
        time.sleep(0.02)
    pytest.fail("timer did not fire in time")


def test_detached_timer_survives_parent_exit_and_fires_at_allocation_cap(tmp_path):
    state, log, marker = (tmp_path / n for n in ("state.json", "events.jsonl", "deleted"))
    command = [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('deleted')", str(marker)]
    # The CLI returns and exits; its child must still execute the harmless command.
    result = subprocess.run([sys.executable, timer.__file__, "arm", "--state", str(state), "--log", str(log),
                             "--allocation-utc", allocation(1), "--", *command], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    rec = await_result(state)
    assert rec["status"] == "fired" and rec["returncode"] == 0 and marker.read_text() == "deleted"
    events = records(log)
    assert [r["event"] for r in events] == ["arming", "armed", "firing", "result"]
    assert events[1]["command"] == command
    assert all(r["cap_s"] == 3600 for r in events)
    assert (dt.datetime.fromisoformat(rec["deadline_utc"]) - dt.datetime.fromisoformat(rec["allocation_utc"])).total_seconds() == 3600


def test_disarm_cancels_deletion_and_is_logged(tmp_path):
    state, log, marker = (tmp_path / n for n in ("state.json", "events.jsonl", "deleted"))
    command = [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).touch()", str(marker)]
    timer.arm(state, log, allocation(0.8), command)
    rec = timer.disarm(state)
    assert rec["status"] == "disarmed"
    time.sleep(1)
    assert not marker.exists()
    assert records(log)[-1]["event"] == "disarmed" and records(log)[-1]["deletion_confirmed"]


def test_failed_deletion_is_logged_without_claiming_success(tmp_path):
    state, log = tmp_path / "state.json", tmp_path / "events.jsonl"
    timer.arm(state, log, allocation(0.5), [sys.executable, "-c", "raise SystemExit(7)"])
    rec = await_result(state)
    assert rec["status"] == "failed" and rec["returncode"] == 7
    assert records(log)[-1]["status"] == "failed"


@pytest.mark.parametrize("remaining", [-1, 3601])
def test_refuses_expired_or_future_allocation_without_launching(tmp_path, remaining):
    with pytest.raises(ValueError, match="allocation must"):
        timer.arm(tmp_path / "state", tmp_path / "log", allocation(remaining), [sys.executable, "-c", "pass"])
    assert not (tmp_path / "state").exists()


def test_refuses_missing_command_or_timezone(tmp_path):
    with pytest.raises(ValueError, match="absolute executable"):
        timer.arm(tmp_path / "state", tmp_path / "log", allocation(5), [])
    with pytest.raises(ValueError, match="UTC offset"):
        timer.arm(tmp_path / "state", tmp_path / "log", "2026-11-26T12:00:00", [sys.executable])


def test_existing_timer_cannot_be_overwritten(tmp_path):
    state, log = tmp_path / "state.json", tmp_path / "events.jsonl"
    timer.arm(state, log, allocation(5), [sys.executable, "-c", "pass"])
    try:
        with pytest.raises(FileExistsError):
            timer.arm(state, log, allocation(5), [sys.executable, "-c", "pass"])
    finally:
        timer.disarm(state)


def test_disarm_refuses_to_race_an_inflight_deletion(tmp_path):
    state, log = tmp_path / "state.json", tmp_path / "events.jsonl"
    rec = {"status": "firing", "allocation_utc": allocation(0), "deadline_utc": allocation(3600), "log": str(log)}
    state.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="already running"):
        timer.disarm(state)
    assert json.loads(state.read_text())["status"] == "firing"


def test_deletion_timeout_kills_and_reaps_command(tmp_path, monkeypatch):
    state, log = tmp_path / "state.json", tmp_path / "events.jsonl"
    rec = {"status": "starting", "allocation_utc": allocation(0), "deadline_utc": allocation(3600),
           "deadline_epoch": time.time() - 1, "command": [sys.executable], "log": str(log)}
    state.write_text(json.dumps(rec))
    calls = []
    class Stuck:
        pid = 12345
        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout:
                raise subprocess.TimeoutExpired("fixture", timeout)
            return -9
    monkeypatch.setattr(timer.subprocess, "Popen", lambda *a, **k: Stuck())
    monkeypatch.setattr(timer.os, "killpg", lambda *a: calls.append(("killpg", a)))
    timer.watch(state)
    rec = json.loads(state.read_text())
    assert rec["status"] == "failed" and rec["error"] == "command_timeout"
    assert calls[0][0] == "wait" and calls[1][0] == "killpg" and calls[2] == ("wait", None)
