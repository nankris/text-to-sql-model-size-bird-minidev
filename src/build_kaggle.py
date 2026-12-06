"""Build a local Kaggle proposal pack, production refuses missing fresh reviews."""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import zipfile
from pathlib import Path

from kaggle_assets import COLLECTION_RESERVE_S
from kaggle_contract import digest, require_reviews, sha, snapshot
from main_reserve import check_main_job

ROOT = Path(__file__).resolve().parents[1]


def check_pilot_caps(cfg):
    if cfg["pilot_script_cap_s"] + cfg["setup_reserve_s"] + 600 > cfg["pilot_wall_cap_s"] or cfg["pilot_wall_cap_s"] >= 21600:
        raise ValueError("Pilot wall cap does not hold script, setup and collection allowances")


def check_main_caps(cfg):
    """Worst case kernel time for a main job, setup plus the runner allowance plus grace plus collection.

    The unchanged runner counts its allowance from its own start, so setup adds to it. The kernel
    timeout is always later than the runner deadline, so the worst case is the sum below.
    """
    worst = cfg["setup_reserve_s"] + cfg["job_wall_cap_s"] - COLLECTION_RESERVE_S + cfg["runner_kill_grace_s"] + COLLECTION_RESERVE_S
    if cfg["main_script_cap_s"] > cfg["job_wall_cap_s"] - COLLECTION_RESERVE_S or worst >= 21600:
        raise ValueError("Main job worst case wall exceeds six hours or the script cap")


def check_model_limits(cfg):
    """Per model output limit and slot size (Deviation 12). The prompt room never falls below the registered 8192 minus 2048."""
    for m in cfg["models"]:
        limit, slot = m.get("max_new_tokens"), m.get("slot_ctx")
        if limit is None and slot is None:
            continue
        if not (isinstance(limit, int) and isinstance(slot, int)) or limit < cfg["engine"]["max_new_tokens"] or limit > 4096:
            raise ValueError("Model output limit outside 2048 to 4096")
        if slot - limit < 8192 - cfg["engine"]["max_new_tokens"] or slot > 16384 or slot % 1024:
            raise ValueError("Model slot size leaves less prompt room than the registered setup")


def build(root, output, *, proposal=False, main=False):
    inputs = snapshot(root)
    reviews = {} if proposal else require_reviews(root, inputs)
    cfg = json.loads((root / "configs/kaggle_redesign.json").read_text())
    if cfg["engine"]["max_new_tokens"] != 2048 or cfg["engine"]["release"] != "b12648":
        raise ValueError("Engine differs from amendment")
    if cfg["allocated_gpu_count"] not in (1, 2) or cfg["job_wall_cap_s"] >= 21600:
        raise ValueError("Quota envelope differs")
    # Setup (downloads) and the collection reserve must fit inside the pilot wall cap, under six hours.
    check_pilot_caps(cfg)
    check_main_caps(cfg)
    check_model_limits(cfg)
    # Only the four measured models have immutable local provenance so far.
    ids = cfg["pilot_ids"]
    jobs = {f"pilot_{m['id']}": dict(kind="pilot", model=m["id"], ids=ids, dataset="d1")
            for m in cfg["models"] if m["id"] in cfg["pilot_models"]}
    if main:
        selection = json.loads((root / "03-plan/redesign-20261128-main-selection.json").read_text())
        if selection["outcome"] != "PROPOSED_MAIN" or selection["pilot_config_sha256"] != inputs["configs/kaggle_redesign.json"]:
            raise ValueError("Main selection missing or config differs")
        jobs = selection["jobs"]
        if not jobs:
            raise ValueError("Main quota selection differs")
        if all("admit_room_h" in j for j in jobs.values()):
            # Deviation 12, jobs run one after another, each is admitted on its own full reserve.
            if any(j["quota_h"] > j["admit_room_h"] for j in jobs.values()):
                raise ValueError("Main quota selection differs")
        elif sum(j["quota_h"] for j in jobs.values()) > selection["available_gpu_h"]:
            raise ValueError("Main quota selection differs")
        for job in jobs.values():
            check_main_job(cfg, job)
        active = {j["model"] for j in jobs.values()}
        if any(not m.get("sha256") for m in cfg["models"] if m["id"] in active):
            raise ValueError("Missing main model pin")
    if any(not m.get("sha256") for m in cfg["models"] if m["id"] in cfg["pilot_models"]):
        raise ValueError("Missing pilot model pin")
    header = dict(proposal_only=proposal, reviewed_inputs_sha256=digest(inputs), inputs=inputs, reviews=reviews,
        status="PROPOSAL" if proposal else "review bound pack", main=main)
    members = {rel: (root / rel).read_bytes() for rel in inputs}
    for name in reviews:
        members[f"04-review/{name}"] = (root / "04-review" / name).read_bytes()
    members["pack.json"] = (json.dumps(header, sort_keys=True, indent=2) + "\n").encode()
    members["jobs.json"] = (json.dumps(jobs, sort_keys=True, indent=2) + "\n").encode()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 28, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, content)
    if snapshot(root) != inputs:
        raise ValueError("Inputs changed during build")
    output.mkdir(parents=True, exist_ok=True)
    payload = archive.getvalue()
    (output / "experiment.zip").write_bytes(payload)
    (output / "experiment.zip.b64").write_bytes(base64.b64encode(payload))
    # One kernel per job. Parameters are explicit operator inputs, no account or credential discovery.
    template = '''import base64, hashlib, io, json, pathlib, subprocess, sys, time, zipfile
# Kernel metadata must enable internet and the GPU. Dataset sources are only the pack and the admission receipt.
KERNEL_STARTED = time.monotonic()
# Kaggle extracts uploaded zip and tar files, so the pack ships as base64 text and is decoded and hash checked here.
PACK = pathlib.Path("/kaggle/input/datasets/nandigamharikrishna/exp2-redesign/experiment.zip.b64")
ASSETS = pathlib.Path("/kaggle/temp/exp2-assets")  # Not /kaggle/working, so the GGUF is never saved as output.
SETUP_LOG = pathlib.Path("/kaggle/working/exp2-setup-download.json")
WATCHDOG_MARKER = pathlib.Path("/kaggle/working/exp2-setup-watchdog.json")
ADMISSION = pathlib.Path("/kaggle/input/datasets/nandigamharikrishna/exp2-admission/admission.json")
JOB = JOB_LITERAL
EXPECTED = "PACK_HASH"
PACK_BYTES = base64.b64decode(PACK.read_bytes(), validate=True)
if hashlib.sha256(PACK_BYTES).hexdigest() != EXPECTED:
    raise RuntimeError("Pack hash differs")
ROOT = pathlib.Path("/kaggle/working/exp2")
ROOT.mkdir(exist_ok=False)
with zipfile.ZipFile(io.BytesIO(PACK_BYTES)) as z:
    z.extractall(ROOT)
cfg = json.loads((ROOT / "configs/kaggle_redesign.json").read_text())
jobs = json.loads((ROOT / "jobs.json").read_text())
# Setup, not measured. The staged receipt is validated first, so a bad receipt wastes no download time.
sys.path.insert(0, str(ROOT / "src"))
import kaggle_assets
kaggle_assets.precheck_admission(ROOT, ADMISSION, JOB)
# Hard stop for setup, a stalled or slow socket cannot hold the allocation past the reserve.
watchdog = kaggle_assets.arm_watchdog(KERNEL_STARTED + cfg["setup_reserve_s"] - time.monotonic(), WATCHDOG_MARKER)
try:
    kaggle_assets.fetch_assets(cfg, jobs[JOB]["model"], ASSETS, SETUP_LOG, deadline=KERNEL_STARTED + cfg["setup_reserve_s"])
finally:
    watchdog.cancel()
kaggle_assets.check_setup_used(time.monotonic() - KERNEL_STARTED, cfg)
# Later than the runner's own deadline, so the runner writes its deadline and quota files and stops the server first.
subprocess.run([sys.executable, str(ROOT / "src/kaggle_runner.py"), "--root", str(ROOT),
    "--artifacts", str(ASSETS), "--job", JOB, "--admission", str(ADMISSION)], check=True,
    timeout=kaggle_assets.runner_timeout_s(cfg, jobs[JOB]))
'''
    kernels = {}
    for job_id in sorted(jobs):
        if not re.fullmatch(r"[a-z0-9_]+", job_id):
            raise ValueError("Job id is not a safe file name")
        kernels[f"kernel_{job_id}.py"] = template.replace("PACK_HASH", sha(payload)).replace("JOB_LITERAL", json.dumps(job_id))
    for name, text in kernels.items():
        (output / name).write_text(text)
    manifest = dict(proposal_only=proposal, reviewed_inputs_sha256=digest(inputs),
        kernel_requirements=dict(enable_internet=True, enable_gpu=True, asset_dir="/kaggle/temp/exp2-assets",
            dataset_sources=["exp2-redesign", "exp2-admission"], setup_reserve_s=cfg["setup_reserve_s"],
            runner_kill_grace_s=cfg["runner_kill_grace_s"], main_reserve_s=cfg["setup_reserve_s"] + cfg["load_cap_s"] + COLLECTION_RESERVE_S),
        artifacts=dict({"experiment.zip": sha(payload), "experiment.zip.b64": sha(base64.b64encode(payload))}, **{n: sha(t.encode()) for n, t in sorted(kernels.items())}),
        members={name: sha(content) for name, content in sorted(members.items())})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposal", action="store_true")
    parser.add_argument("--main", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "05-runs/redesign-20261128-proposal")
    args = parser.parse_args()
    try:
        result = build(ROOT, args.output, proposal=args.proposal, main=args.main)
    except ValueError as error:
        parser.exit(2, f"BLOCKED, {error}\n")
    print(json.dumps({k: result[k] for k in ("proposal_only", "reviewed_inputs_sha256", "artifacts")}, indent=2))
