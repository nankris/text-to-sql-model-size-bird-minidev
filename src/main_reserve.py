"""Main job reserve arithmetic, setup and collection allowances only, no scoring or timing code.

split_jobs in kaggle_contract reserves 1800 seconds per job. A main job must also hold the
download (setup_reserve_s), the model load (load_cap_s) and the collection reserve, so the
reserve is larger by the difference. This module adds that difference on top of split_jobs.
"""
from __future__ import annotations

import math

from kaggle_assets import COLLECTION_RESERVE_S
from kaggle_contract import split_jobs

SPLIT_JOBS_RESERVE_S = 1800  # Hard coded inside kaggle_contract.split_jobs.


def main_reserve_s(cfg):
    return cfg["setup_reserve_s"] + cfg["load_cap_s"] + COLLECTION_RESERVE_S


def extra_reserve_s(cfg):
    return main_reserve_s(cfg) - SPLIT_JOBS_RESERVE_S


def split_main_jobs(cfg, model, dataset, ids, seconds_per_item, **kw):
    extra = extra_reserve_s(cfg)
    gpus = cfg["allocated_gpu_count"]
    jobs = split_jobs(model, dataset, ids, seconds_per_item, gpu_count=gpus, job_wall_s=cfg["job_wall_cap_s"] - extra)
    out = []
    for job in jobs:
        wall = math.ceil(job["projected_wall_s"] + extra)
        out.append(dict(job, projected_wall_s=job["projected_wall_s"] + extra, wall_cap_s=wall, quota_h=wall * gpus / 3600, reserve_s=main_reserve_s(cfg)))
    return out


def check_main_job(cfg, job):
    """Refuse a selected job whose wall cap does not hold items plus setup, load and collection."""
    reserve = main_reserve_s(cfg)
    gpus = cfg["allocated_gpu_count"]
    if job.get("reserve_s") != reserve:
        raise ValueError("Main job was not planned with the download, load and collection reserve")
    items_s = job["projected_wall_s"] - reserve
    if items_s <= 0 or job["wall_cap_s"] < math.ceil(items_s + reserve) or job["wall_cap_s"] > cfg["job_wall_cap_s"]:
        raise ValueError("Main job wall cap does not hold download, load and collection reserves")
    if abs(job["quota_h"] - job["wall_cap_s"] * gpus / 3600) > 1e-9:
        raise ValueError("Main job quota differs from its wall cap")
