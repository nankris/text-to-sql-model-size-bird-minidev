"""expkit: seeding, environment capture, run logging and the compute approval guard.

Every run goes through `start_run(...)`, which refuses GPU/Kaggle/Colab runs until
04-review/approval.md holds an APPROVED-BY-HARI line, and writes 05-runs/<run_id>/run.json.

    from expkit import start_run
    with start_run(cfg, cfg_path) as run:
        ...                      # do work, use run.seed
        run.save_raw("items.jsonl", rows)   # raw per-item outputs
        run.metrics["note"] = "..."
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
GPU_DEVICES = {"cuda", "gpu", "mps", "mlx"}  # any GPU incl. Mac MPS needs approval; CPU pilots do not
REMOTE_PLATFORMS = {"kaggle", "colab"}


def now_ist() -> str:
    return dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def set_seeds(seed: int, *, device: str = "cpu") -> None:
    """Seed installed libraries, initializing MLX only when explicitly selected."""
    device = str(device).lower()
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.random.default_generator.manual_seed(seed)
        if device in {"cuda", "gpu"} and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:
        pass
    if device == "mlx":
        import mlx.core as mx
        mx.random.seed(seed)


def _cmd(args: list[str]) -> str | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        return None


def capture_env() -> dict:
    """Hardware and software versions. No environment variables are recorded (secrets)."""
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "hostname_hash": hashlib.sha256(platform.node().encode()).hexdigest()[:10],
    }
    pk = {}
    # Distribution metadata does not initialize optional native runtimes.
    # Keep the historical package keys; mlx_lm is distributed as mlx-lm.
    for name, distribution in (
        ("numpy", "numpy"), ("torch", "torch"), ("transformers", "transformers"),
        ("datasets", "datasets"), ("accelerate", "accelerate"), ("mlx", "mlx"),
        ("mlx_lm", "mlx-lm"), ("vllm", "vllm"), ("scipy", "scipy"),
    ):
        try:
            pk[name] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            pass
        except Exception as exc:
            # Preserve a usable ledger and expose metadata errors without secrets.
            env.setdefault("package_metadata_errors", {})[name] = type(exc).__name__
    env["packages"] = pk
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
            env["nvidia_smi"] = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,memory.total", "--format=csv,noheader"])
        elif torch.backends.mps.is_available():
            env["gpu"] = "apple-mps"
    except Exception:
        pass
    if sys.platform == "darwin":
        env["chip"] = _cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _cmd(["sysctl", "-n", "hw.memsize"])
        env["mem_gb"] = round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None
    return env


def git_state() -> dict:
    return {
        "commit": _cmd(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "dirty": bool(_cmd(["git", "-C", str(ROOT), "status", "--porcelain"])),
    }


def approval_status() -> str | None:
    f = ROOT / "04-review" / "approval.md"
    if not f.exists():
        return None
    for line in f.read_text().splitlines():
        if re.match(r"^APPROVED-BY-HARI:\s*\d{4}-\d{2}-\d{2}", line.strip()):
            return line.strip()
    return None


def require_approval(cfg: dict) -> str | None:
    """Raise unless GPU/remote compute is approved. CPU-only runs pass without approval."""
    device = str(cfg.get("device", "cpu")).lower()
    plat = str(cfg.get("platform", "mac")).lower()
    if device in GPU_DEVICES or plat in REMOTE_PLATFORMS:
        line = approval_status()
        if not line:
            raise SystemExit(
                f"BLOCKED: device={device} platform={plat} needs Hari's approval in 04-review/approval.md "
                "(APPROVED-BY-HARI: ...). CPU-only pilots are allowed."
            )
        return line
    return None


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Run:
    def __init__(self, cfg: dict, cfg_path: str, seed: int, run_id: str):
        self.cfg, self.cfg_path, self.seed, self.run_id = cfg, cfg_path, seed, run_id
        self.dir = ROOT / "05-runs" / run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.metrics: dict = {}
        self.timings: dict = {}

    def save_raw(self, name: str, rows) -> Path:
        """Raw per-item outputs. list[dict] -> jsonl; str -> text; other -> json."""
        p = self.dir / name
        if isinstance(rows, str):
            p.write_text(rows)
        elif isinstance(rows, list) and rows and isinstance(rows[0], dict):
            with p.open("w") as f:
                for r in rows:
                    f.write(json.dumps(r, default=str) + "\n")
        else:
            p.write_text(json.dumps(rows, indent=1, default=str))
        return p

    @contextlib.contextmanager
    def timer(self, name: str):
        t0 = time.perf_counter()
        yield
        self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - t0


@contextlib.contextmanager
def start_run(cfg: dict, cfg_path: str, seed: int | None = None, tag: str = ""):
    approval = require_approval(cfg)
    seed = int(seed if seed is not None else cfg.get("seeds", [0])[0])
    set_seeds(seed, device=cfg.get("device", "cpu"))
    kind = cfg.get("kind", "pilot")
    run_id = f"{dt.datetime.now(IST).strftime('%Y%m%d-%H%M%S')}-{kind}-s{seed}{('-' + tag) if tag else ''}"
    run = Run(cfg, cfg_path, seed, run_id)
    record = {
        "run_id": run_id, "kind": kind, "seed": seed, "config_path": cfg_path,
        "config_sha256": file_sha256(cfg_path) if Path(cfg_path).exists() else None,
        "config": cfg, "git": git_state(), "env": capture_env(), "approval": approval,
        "start": now_ist(), "status": "running",
    }
    (run.dir / "run.json").write_text(json.dumps(record, indent=1, default=str))
    t0 = time.perf_counter()
    try:
        yield run
        record["status"] = "ok"
    except BaseException as e:
        record["status"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        record.update(end=now_ist(), wall_s=round(time.perf_counter() - t0, 3),
                      timings_s={k: round(v, 4) for k, v in run.timings.items()}, metrics=run.metrics)
        (run.dir / "run.json").write_text(json.dumps(record, indent=1, default=str))


def load_config(path: str) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())
