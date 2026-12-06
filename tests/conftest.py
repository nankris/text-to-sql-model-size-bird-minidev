"""Shared fixtures for the pilot d runner tests. CPU only. No network, no GPU, no Colab.

make_repo builds a tiny git repo that looks like the experiment (real src files, small fake data) so the builder, the
runner and the fake llama server are exercised end to end exactly as they would be, minus the engine download.
"""
import copy
import socket
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REAL = Path(__file__).resolve().parents[1]
SRC = REAL / "src"
sys.path.insert(0, str(SRC))

import build_colab_v3 as builder  # noqa: E402
import colab_pilot_v3 as v3  # noqa: E402

FAKE_SERVER = SRC / "fake_llama_server.py"
FIRST = "APPROVED-BY-HARI: 2026-11-23 09:02 IST via CLI: \"go both\""
CONT = "APPROVED-BY-HARI: 2026-11-25 10:00 IST continuation-1 pilot d, test fixture line"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(root, *a):
    return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout


def fake_prompts(n=500):
    return "".join(json.dumps({"question_id": i, "db_id": "db", "prompt": f"Task. QID={i} write sql"}) + "\n" for i in range(n))


def pilot_ids():
    import numpy as np
    return sorted(np.random.default_rng(1).choice(500, 40, replace=False).tolist())


def gen_row(q, error=False):
    if error:
        return {"question_id": q, "db_id": "db", "error": "timed out", "wall_s": 3.0}
    return {"question_id": q, "db_id": "db", "reply": f"```sql\nSELECT {q}\n```", "reasoning": "", "finish": "stop", "sql": f"SELECT {q}",
            "extract": "ok_fence", "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "timings": {}, "wall_s": 1.0}


def make_repo(tmp_path, approval=True, reviews=True, g12b_error_ids=(), g12b_missing=5):
    root = tmp_path / "exp"
    for d in ("src", "configs", "03-plan", "04-review", "05-runs/colab-pilot-c/out/pilot_out", "fake"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for f in ("expkit.py", "colab_pilot_v3.py", "build_colab_v3.py", "extract.py"):
        shutil.copy(SRC / f, root / "src" / f)
    prompts = fake_prompts().encode()
    (root / "fake" / "mini_dev_sqlite.jsonl").write_bytes(prompts)
    cfg = yaml.safe_load((REAL / "configs" / "pilot_d.yaml").read_text())
    cfg["data"]["prompt"]["sha256"] = sha(prompts)
    cfg["device"] = "cpu"  # real optional backends must never initialize in these fake-run fixtures
    cfg["budget"].update(script_deadline_s=120, request_timeout_s=5, setup_s=2, teardown_s=1, engine_s=5, min_left_to_start_model_s=5, poll_s=0.1,
                         health_poll_s=0.1, watchdog_poll_s=0.2, require_gpu=False)
    for m in cfg["budget"]["models"].values():
        m.update(download_wait_s=10, load_s=10, gen_s=30)
    (root / "configs" / "pilot_d.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for m in cfg["models"]:
        (root / "fake" / m["file"]).write_bytes(f"fake gguf {m['id']}".encode())
    (root / "03-plan" / "preregistration.md").write_text("plan")
    (root / "03-plan" / "continuation-1.md").write_text("continuation plan")
    lines = ["# approval", FIRST] + ([CONT] if approval else [])
    (root / "04-review" / "approval.md").write_text("\n".join(lines) + "\n")
    if reviews:
        for f in builder.REVIEW_FILES:
            (root / "04-review" / f).write_text("review")
    ids = pilot_ids()
    pdir = root / "05-runs" / "colab-pilot-c" / "out" / "pilot_out"
    pj = json.dumps({"pilot_question_ids": ids,
                     "downloads": {m["id"]: {"sha256": sha(f"fake gguf {m['id']}".encode())} for m in cfg["models"]}})
    (pdir / "pilot.json").write_text(pj)
    srcs = {"out/pilot_out/pilot.json": sha(pj.encode())}
    for mid, keep in (("q7b", ids), ("q14b", ids), ("g12b", ids[: 40 - g12b_missing])):
        rows = [gen_row(q) for q in keep]
        rows += [gen_row(q, error=True) for q in g12b_error_ids if mid == "g12b"]
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (pdir / f"gen_{mid}.jsonl").write_text(text)
        srcs[f"out/pilot_out/gen_{mid}.jsonl"] = sha(text.encode())
    (root / "05-runs" / "colab-pilot-c" / "metrics.json").write_text(json.dumps({"sources_sha256": srcs}))
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    git(root, "add", "-A")
    if reviews:
        # Synthetic review evidence for CPU tests only, never an experiment verdict.
        digest = builder.reviewed_inputs(root)["sha256"]
        for f in builder.CRITIQUE_FILES:
            (root / "04-review" / f).write_text(
                f"TEST FIXTURE ONLY\nREVIEWED-INPUTS-SHA256: {digest}\nVERDICT: PASS\n")
        git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "fixture")
    return root


class FakeHooks(v3.Hooks):
    """Replaces network, GPU, process group and pkill. Runs the real runner logic against fake_llama_server.py."""
    use_process_group = False
    min_reuse_bytes = 1

    def __init__(self, repo, knobs=None, log_path=None, delay="0.05"):
        self.repo, self.knobs, self.log_path, self.delay = Path(repo), knobs or {}, log_path, delay
        self.killed = False
        self.kill_snapshot = None
        self.run_dir = None
        self.fetched = []
        self.pkilled = 0

    def head_etag(self, url):
        return sha((self.repo / "fake" / url.rsplit("/", 1)[1]).read_bytes())

    def fetch(self, url, dest, timeout):
        self.fetched.append(url.rsplit("/", 1)[1])
        shutil.copy(self.repo / "fake" / url.rsplit("/", 1)[1], dest)

    def prepare_engine(self, pilot):
        (pilot.out / "llama_server_help.txt").write_text("fake help")
        return {"server": "fake", "help_flags": {"--no-webui": True}, "version": "fake"}, dict(os.environ)

    def server_cmd(self, eng, model, path, port, help_flags):
        env = {"FAKE_DELAY_S": self.delay, "FAKE_LOAD_S": "0.2", **self.knobs.get(model["id"], {})}
        if self.log_path:
            env["FAKE_LOG_PATH"] = str(self.log_path)
        return ["env", *[f"{k}={v}" for k, v in env.items()], sys.executable, str(FAKE_SERVER), "--port", str(port)]

    def smi_fields(self):
        return None

    def gpu_name(self):
        return "FakeGPU"

    def hard_kill(self):
        self.killed = True
        if self.run_dir is not None:
            self.kill_snapshot = json.loads((Path(self.run_dir) / "run.json").read_text())

    def after_model(self, path):
        pass

    def pkill_servers(self):
        self.pkilled += 1

    def stray_servers(self):
        return ""


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path)


def free_ports(n=4):
    """OS assigned ports, so that a second suite running on this Mac (the fixed 18080 to 18083 were shared) cannot collide."""
    socks = []
    try:
        for _ in range(n):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def build_header(root, tmp_path, dry_run=False):
    out = tmp_path / "build_out"
    r = builder.build(root, out, dry_run=dry_run)
    header = copy.deepcopy(r["header"])
    return header, out


def make_pilot(header, hooks, tmp_path):
    return v3.Pilot(header, hooks, work=tmp_path / "work", root=tmp_path / "replica", zip_path=tmp_path / "out.zip")
