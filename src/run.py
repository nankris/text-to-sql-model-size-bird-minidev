"""Experiment entry point. Replace `run_one` with the real work; keep the logging contract.

uv run python src/run.py --config configs/pilot.yaml           # all seeds in the config
uv run python src/run.py --config configs/full.yaml --seed 1   # one seed
"""
from __future__ import annotations

import argparse
import random

from expkit import load_config, start_run


def run_one(cfg: dict, run) -> None:
    """Placeholder workload: replace. Must save raw per-item outputs, not only aggregates."""
    rows = []
    n = cfg["data"].get("n_items")
    n = n if isinstance(n, int) else 8
    with run.timer("work"):
        for i in range(n):
            rows.append({"item": i, "score": random.random()})
    run.save_raw("items.jsonl", rows)
    run.metrics["n_items"] = len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = [a.seed] if a.seed is not None else cfg.get("seeds", [0])
    for s in seeds:
        with start_run(cfg, a.config, seed=s) as run:
            run_one(cfg, run)
            print(f"done {run.run_id}")


if __name__ == "__main__":
    main()
