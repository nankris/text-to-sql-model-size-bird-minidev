"""Prospective quota planning and review binding, no platform calls."""
from __future__ import annotations

import hashlib
import datetime as dt
import json
import math
import re
import subprocess
from pathlib import Path

from build_colab_v3 import norm_review_line

REVIEWS = ("redesign-20261128-skeptic.md", "redesign-20261128-reviewer.md")
APPROVAL = "APPROVED-BY-HARI 2026-11-28 18:27 IST (redesign)"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root):
    paths = set()
    for directory in ("src", "configs", "tests", "03-plan"):
        paths.update(p for p in (root / directory).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    paths.update(root / p for p in ("04-review/approval.md", "pyproject.toml", "uv.lock",
        "data/baseline_inference__mini_dev_sqlite.jsonl", "data/d3_subset200.jsonl",
        "data/prompt_stats.json", "06-analysis/redesign-20261128-diagnostics.json"))
    manifest = {}
    for p in sorted(paths):
        if p.is_symlink():
            raise ValueError("Symlink in review inputs")
        manifest[p.relative_to(root).as_posix()] = sha(p.read_bytes())
    return manifest


def digest(manifest):
    return sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())


def require_reviews(root, manifest, *, committed=True):
    if committed:
        for rel, expected in manifest.items():
            result = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{rel}"], capture_output=True)
            if result.returncode or sha(result.stdout) != expected:
                raise ValueError("Review inputs must be committed and clean")
    if not any(line.startswith(APPROVAL) for line in (root / "04-review/approval.md").read_text().splitlines()):
        raise ValueError("Missing redesign approval record")
    evidence = {}
    for name in REVIEWS:
        path = root / "04-review" / name
        if not path.exists():
            raise ValueError(f"Fresh independent review missing, {name}")
        lines = [norm_review_line(x) for x in path.read_text().splitlines() if norm_review_line(x)]
        if [x for x in lines if re.search(r"\bVERDICT\b", x, re.I)] != ["VERDICT: PASS"] or lines[-1] != "VERDICT: PASS":
            raise ValueError("Fresh review has no unambiguous final approval verdict")
        if [x for x in lines if x.startswith("REVIEWED-INPUTS-SHA256:")] != [f"REVIEWED-INPUTS-SHA256: {digest(manifest)}"]:
            raise ValueError("Fresh review binding differs")
        evidence[name] = sha(path.read_bytes())
    return evidence


def quota_available(remaining_h, reserved_h, gpu_count=1):
    if gpu_count not in (1, 2) or not all(math.isfinite(x) and x >= 0 for x in (remaining_h, reserved_h)):
        raise ValueError("Invalid quota measurement")
    if remaining_h > 30 or reserved_h > remaining_h:
        raise ValueError("Invalid weekly quota")
    return max(0, min(24.0, remaining_h-reserved_h-6.0))


def split_jobs(model, dataset, ids, seconds_per_item, *, gpu_count=1, job_wall_s=19800):
    if not math.isfinite(seconds_per_item) or seconds_per_item <= 0 or gpu_count not in (1, 2):
        raise ValueError("Invalid timing or GPU count")
    if not 1800 < job_wall_s < 21600:
        raise ValueError("Job must be shorter than six hours")
    # Setup and collection allowances consume 1800 seconds per job.
    size = int((job_wall_s-1800) // seconds_per_item)
    if size < 1:
        raise ValueError("A single request cannot fit")
    return [dict(model=model, dataset=dataset, ids=ids[i:i+size],
                 projected_wall_s=1800+len(ids[i:i+size])*seconds_per_item,
                 wall_cap_s=math.ceil(1800+len(ids[i:i+size])*seconds_per_item),
                 quota_h=math.ceil(1800+len(ids[i:i+size])*seconds_per_item)*gpu_count/3600)
            for i in range(0, len(ids), size)]


ADMISSION_WINDOW_S = 3600


def require_admission(receipt, cfg, job, job_id, inputs_digest, kernel_start):
    """The staged receipt holds only observations made before submission.

    The allocation start is recorded by the runner from its own UTC clock, never
    taken from the receipt. A receipt that carries one is refused.
    """
    if "allocation_started_utc" in receipt:
        raise ValueError("Staged receipt must not carry an allocation start")
    if kernel_start.tzinfo is None:
        raise ValueError("Kernel start requires a timezone")
    def timestamp(key):
        value = dt.datetime.fromisoformat(receipt[key].replace("Z", "+00:00"))
        if value.tzinfo is None:
            raise ValueError("Admission timestamps require a timezone")
        return value
    observed, reset = (timestamp(k) for k in ("observed_at_utc", "quota_reset_utc"))
    if not 0 <= (kernel_start-observed).total_seconds() <= ADMISSION_WINDOW_S or reset <= kernel_start:
        raise ValueError("Admission receipt is stale or postdates the kernel start")
    count = cfg["allocated_gpu_count"]
    wall = cfg["pilot_wall_cap_s"] if job["kind"] == "pilot" else job["wall_cap_s"]
    needed = count*wall/3600
    spent = receipt["experiment_gpu_h_used"]
    if not isinstance(spent, (int, float)) or not math.isfinite(spent) or spent < 0:
        raise ValueError("Invalid cumulative experiment hours")
    if receipt["job_id"] != job_id or receipt["allocated_gpu_count"] != count or receipt["reviewed_inputs_sha256"] != inputs_digest:
        raise ValueError("Admission binding differs")
    if needed > quota_available(receipt["remaining_gpu_h"], receipt["other_reserved_gpu_h"], count) or spent+needed > 24:
        raise ValueError("Insufficient quota for the complete job envelope")
    if not receipt.get("termination_route_verified") or receipt["platform_wall_cap_s"] > wall or receipt["platform_wall_cap_s"] <= 600:
        raise ValueError("Platform termination control is missing")
    # Script allowance counts from the runner's own start, minus the collection reserve.
    return max(0, wall-600)


def length_report(rows):
    """Descriptive only. No scorer reads this, the frozen extractor decides credit."""
    truncated = [r for r in rows if "error" not in r and r.get("finish") == "length"]
    return dict(n=len(rows), truncated=len(truncated),
                truncated_with_closed_fence=sum(r.get("extract") == "ok_fence" for r in truncated))


def pilot_gate(rows, expected_ids):
    ids = [r["question_id"] for r in rows]
    n = len(expected_ids)
    complete = n > 0 and sorted(ids) == sorted(expected_ids) and len(set(ids)) == n
    successful = complete and all("error" not in r for r in rows)
    return bool(successful and
        all(r["usage"]["prompt_tokens"] + 2048 <= 8192 for r in rows) and
        all(not r.get("reasoning") and not any(t in r.get("reply", "") for t in ("<think>", "<|channel>")) and
            not r["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0) for r in rows) and
        sum(r["extract"] in ("ok_fence", "ok_nofence") for r in rows)/n >= .95 and
        sum(r["finish"] == "length" for r in rows)/n < .20)
