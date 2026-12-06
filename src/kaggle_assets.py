"""Per job asset download for a generated Kaggle kernel, plain HTTPS GET only.

Setup time, not measured time. Nothing here is read by the runner, the scorer or any
timing gate. Each job fetches its own model file plus the two engine archives into a
directory outside the saved output, verifies every sha256 against the pinned config and
raises on any mismatch. There is no resume, no retry, no token, no credential and no
package install.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

CHUNK = 4 << 20
READ_TIMEOUT_S = 60
HEX64 = re.compile(r"[0-9a-f]{64}")
COLLECTION_RESERVE_S = 600  # Same value as the collection reserve inside kaggle_contract.require_admission.


def model_url(model):
    return f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{model['file']}"


def plan_assets(cfg, model_id):
    """Return (name, url, sha256) for this job only, refusing a missing or null pin."""
    matches = [m for m in cfg["models"] if m["id"] == model_id]
    if len(matches) != 1:
        raise ValueError("Job model is not pinned exactly once")
    model = matches[0]
    assets = [(model["file"], model_url(model), model.get("sha256"))]
    for key in ("llama", "cudart"):
        asset = cfg["engine"]["assets"][key]
        assets.append((Path(asset["url"]).name, asset["url"], asset.get("sha256")))
    for name, url, expected in assets:
        if not isinstance(expected, str) or not HEX64.fullmatch(expected):
            raise ValueError(f"Null or malformed sha256 pin for {name}")
        if not name or name != Path(name).name or name.startswith("."):
            raise ValueError("Asset name is not a plain file name")
        if not url.startswith("https://"):
            raise ValueError("Asset URL is not HTTPS")
    if len({name for name, _, _ in assets}) != 3:
        raise ValueError("Asset names collide")
    return assets


def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def download_one(url, dest, expected, *, deadline, opener=urllib.request.urlopen, clock=time.monotonic):
    """Stream one full GET to dest, verify sha256, keep the file only if it matches."""
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    size = 0
    start_utc, begin = _utc(), clock()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "exp2-kernel"})
        with opener(request, timeout=READ_TIMEOUT_S) as response, part.open("wb") as out:
            for block in iter(lambda: response.read(CHUNK), b""):
                if clock() >= deadline:
                    raise TimeoutError("Setup time reserve exhausted during download")
                out.write(block)
                digest.update(block)
                size += len(block)
        got = digest.hexdigest()
        if got != expected:
            raise ValueError(f"sha256 mismatch for {dest.name}")
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        record = dict(file=dest.name, url=url, start_utc=start_utc, end_utc=_utc(),
                      seconds=clock()-begin, bytes=size, sha256=digest.hexdigest(), expected_sha256=expected)
    return record


def fetch_assets(cfg, model_id, dest, log_path, *, deadline, opener=urllib.request.urlopen,
                 clock=time.monotonic, url_override=None):
    """Download and verify this job's assets. The small json log is written even on failure.

    url_override maps a file name to a replacement URL, for localhost tests only. The
    kernel never passes it. The sha256 pins are not overridable.
    """
    plan = plan_assets(cfg, model_id)  # Validates every pin before any network use.
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    log = dict(kind="setup_download_not_measured", job_model=model_id, start_utc=_utc(), files=[], ok=False)
    began = clock()
    try:
        for name, url, expected in plan:
            record = dict(file=name, url=(url_override or {}).get(name, url), start_utc=_utc())
            try:
                record = download_one(record["url"], dest / name, expected, deadline=deadline,
                                      opener=opener, clock=clock)
            except BaseException as exc:
                record.update(error=type(exc).__name__)
                log["files"].append(record)
                raise
            log["files"].append(record)
        log["ok"] = True
    finally:
        log.update(end_utc=_utc(), seconds=clock()-began, bytes=sum(f.get("bytes", 0) for f in log["files"]))
        Path(log_path).write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")
    return log


def arm_watchdog(seconds, marker_path=None, *, exit_fn=os._exit):
    """Hard stop for setup. After `seconds` the process exits with code 124, whatever it is doing.

    The per chunk deadline check cannot interrupt a read that is blocked on a slow but alive
    socket, so this timer runs on its own thread and ends the process. It is cancelled by the
    caller once download and hash verification have finished. A one line marker is written
    before the exit when a path is given, the write failing never prevents the exit.
    """
    def expire():
        try:
            if marker_path is not None:
                Path(marker_path).write_text(json.dumps(
                    dict(kind="setup_watchdog_expired_not_measured", end_utc=_utc(), exit_code=124)) + "\n")
        except Exception:
            pass
        exit_fn(124)
    timer = threading.Timer(max(0.0, seconds), expire)
    timer.daemon = True
    timer.start()
    return timer


def precheck_admission(root, admission_path, job_id, now=None):
    """Validate the staged receipt before any download, so a bad receipt wastes no allocation time.

    Uses the unchanged require_admission, with the kernel start as the clock. The runner checks
    again at its own later start, this is a necessary condition, not a replacement.
    """
    from kaggle_contract import require_admission
    root = Path(root)
    cfg = json.loads((root / "configs/kaggle_redesign.json").read_text())
    job = json.loads((root / "jobs.json").read_text())[job_id]
    header = json.loads((root / "pack.json").read_text())
    receipt = json.loads(Path(admission_path).read_text())
    return require_admission(receipt, cfg, job, job_id, header["reviewed_inputs_sha256"],
                             now or dt.datetime.now(dt.timezone.utc))


def runner_allowance_s(cfg, job):
    """The script allowance the unchanged runner will use, counted from the runner's own start."""
    if job["kind"] == "pilot":
        return min(cfg["pilot_wall_cap_s"] - COLLECTION_RESERVE_S, cfg["pilot_script_cap_s"])
    return min(job["wall_cap_s"] - COLLECTION_RESERVE_S, cfg["main_script_cap_s"])


def runner_timeout_s(cfg, job):
    """Kernel subprocess timeout, always later than the runner's own deadline by a fixed grace.

    The runner then fires its deadline first, so deadline.json and quota_record.json are written
    and the llama server is killed. The grace is not reduced by setup time, which would make the
    kernel kill the runner first.
    """
    return runner_allowance_s(cfg, job) + cfg["runner_kill_grace_s"]


def check_setup_used(setup_s, cfg):
    if setup_s > cfg["setup_reserve_s"]:
        raise RuntimeError("Setup consumed the job allowance")
