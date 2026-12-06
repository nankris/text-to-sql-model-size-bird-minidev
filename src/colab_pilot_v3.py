"""Colab T4 pilot runner v3 for the text to SQL ladder: continuation 1, pilot d (generation only).

Scoring is not done here. It runs later on the Mac CPU from the saved generations (src/pilot_score.py).
Plan: 03-plan/continuation-1.md. This file changes the runner only. Models, prompts, flags, seeds, token limits,
extraction rule, gates and thresholds are exactly those of pilot c (src/colab_pilot_v2.py) and the preregistration.

What is new compared with v2:
1. expkit is used. The builder embeds src/expkit.py, 04-review/approval.md and the config; this script writes them into
   a replica tree, loads expkit from it and calls start_run, so seeds, environment, git state (embedded by the builder,
   there is no .git on the runtime), config hash and the approval guard are recorded in run.json next to all raw outputs.
2. Every model has its own budgets: download wait, load, generation. No new request starts after the generation
   budget, so no in flight request is cut into a fake error row. A model that runs out of budget is marked partial and
   the next model still runs. The global hard deadline stays as a failsafe: before it kills the process group it rewrites
   run.json, writes the zip and COLLECT_READY (with deadline_hit true), so the collector never waits for a file that cannot
   appear (pilot c was killed without any zip). worst_case_schedule() sums setup, per model download wait, load, generation
   window, in flight tail and teardown; the builder refuses a config whose sum does not fit under the soft deadline.
3. Resume: the header lists question ids already completed (rows without error) per model. Only the rest is requested.
   A model with nothing to do is skipped without download, load or server. Rows go to new files in this run directory;
   earlier files are never touched.
4. Outputs go to a fresh run directory (exist_ok False), so stale logs from an earlier session cannot be mistaken for
   this run (pilot c shipped a ge4b log from pilot b).
5. Port: the first free candidate port is used and recorded (8080 is taken by Colab itself).
6. GPU sampling also records power draw, the maximum SM clock and the throttle reason bitmask, to explain slow clocks.
7. GPU memory.used is sampled before every server start. The parent process holds a CUDA context (expkit imports torch
   and asks for the device name), so peak VRAM is reported both raw and net of that baseline; pilot c had no such context.
8. A downloaded or reused GGUF must match the HF LFS etag AND the sha256 recorded in pilot b and c (pinned in the header
   by the builder, G-12B included, so pilot c and pilot d rows of G-12B come from the same file). A mismatch fails closed.
9. The server process and the Smi sampler are released in a finally block, whatever happens inside a model.
10. The continuation 1 approval line is stored in the run config and metrics of run.json and must appear in the embedded
    04-review/approval.md. A dry run cell stops at once.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEADER_JSON = r'''__HEADER__'''
HEADER_PLACEHOLDER = "__HEAD" + "ER__"

FENCE = re.compile(r"```(?:sql|SQL|sqlite)?[ \t]*\n(.*?)```", re.S)


def extract_sql(reply, finish_reason="stop"):
    """Copy of src/extract.py (frozen before any model output). A test pins the two to the same behaviour."""
    if reply is None or not reply.strip():
        return "", "empty"
    blocks = FENCE.findall(reply)
    if blocks:
        sql = blocks[-1].strip()
        return (sql, "ok_fence") if sql else ("", "empty")
    if finish_reason == "length":
        return "", "truncated"
    sql = re.sub(r"```(?:sql|SQL)?", "", reply).strip()
    return (sql, "ok_nofence") if sql else ("", "empty")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def find_free_port(candidates, host="127.0.0.1"):
    """First bindable candidate; only address-in-use errors count as busy ports."""
    import errno
    candidates = list(candidates)
    busy = []
    for p in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, p))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                busy.append(p)
            else:
                return p, busy
    raise RuntimeError(f"no free port among {list(candidates)}")


def summarize_rows(rows, max_slot_ctx=8192):
    """Per model summary of the rows written in this session. Pure function (tested)."""
    ok = [r for r in rows if "error" not in r]
    res = {"rows": len(rows), "errors": len(rows) - len(ok)}
    res["extract_counts"] = dict(Counter(r["extract"] for r in ok))
    res["finish_counts"] = dict(Counter(r["finish"] for r in ok))
    pt = [r["usage"]["prompt_tokens"] for r in ok if r.get("usage")]
    ct = [r["usage"]["completion_tokens"] for r in ok if r.get("usage")]
    res["prompt_tokens_max"] = max(pt) if pt else None
    res["completion_tokens_mean"] = sum(ct) / len(ct) if ct else None
    res["overflow"] = sum(1 for r in ok if r.get("usage") and r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] > max_slot_ctx)
    res["reasoning_nonempty"] = sum(1 for r in ok if r.get("reasoning"))
    res["think_tag_in_reply"] = sum(1 for r in ok if "<think>" in r["reply"] or "<|channel>" in r["reply"] or "thought" in r["reply"][:40].lower())
    tm = [r["timings"] for r in ok if r.get("timings")]
    if tm:
        res["decode_tps_mean"] = sum(x["predicted_per_second"] for x in tm) / len(tm)
        res["prefill_tps_mean"] = sum(x["prompt_per_second"] for x in tm) / len(tm)
    w = [r["wall_s"] for r in ok]
    # two requests in flight at all times (-np 2): wall per question is about sum(wall)/2/n
    res["slot_s_per_question"] = (sum(w) / 2 / len(w)) if w else None
    n_ext = sum(1 for r in ok if r["extract"] in ("ok_fence", "ok_nofence"))
    res["extract_rate"] = (n_ext / len(ok)) if ok else None
    res["truncated_rate"] = (res["finish_counts"].get("length", 0) / len(ok)) if ok else None
    return res


CONT_APPROVAL_RE = re.compile(r"^APPROVED-BY-HARI:\s*\d{4}-\d{2}-\d{2}.*\bcontinuation[ _-]?1\b", re.I)


def worst_case_schedule(B, active_ids):
    """Budgeted seconds on the script clock, models in run order (plan 3.3 lists excluded hook timeouts).

    setup_s, then per model: download wait + load + generation window; for every model except the last also the in flight
    request tail (request_timeout_s) and the teardown. The last model's tail is covered by the gap between the soft and the
    hard deadline. ok means the last generation window closes before the soft deadline, so no model loses its window.
    """
    t = B["setup_s"]
    steps = []
    for i, mid in enumerate(active_ids):
        mb = B["models"][mid]
        t0 = t
        t += mb["download_wait_s"] + mb["load_s"] + mb["gen_s"]
        gen_end = t
        if i < len(active_ids) - 1:
            t += B["request_timeout_s"] + B["teardown_s"]
        steps.append({"model": mid, "start_s": t0, "gen_window_closes_s": gen_end, "next_model_starts_s": t})
    soft = B["script_deadline_s"] - B["request_timeout_s"]
    return {"steps": steps, "sum_s": t, "soft_deadline_s": soft, "hard_deadline_s": B["script_deadline_s"], "slack_s": soft - t,
            "ok": t <= soft and B["script_deadline_s"] <= 2880 and B["script_deadline_s"] < B["runtime_wall_cap_s"]}


def load_module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Hooks:
    """Everything that touches the network, the GPU or the process group. Tests replace these."""
    use_process_group = True
    min_reuse_bytes = 10 ** 9

    def head_etag(self, url):
        p = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True, timeout=60)
        etag = None
        for line in p.stdout.splitlines():
            if line.lower().startswith("x-linked-etag:"):
                etag = line.split(":", 1)[1].strip().strip('"')
        return etag

    def fetch(self, url, dest, timeout):
        r = subprocess.run(["curl", "-fL", "--retry", "3", "--retry-delay", "5", "-o", str(dest), url], timeout=max(10, timeout))
        assert r.returncode == 0, "curl failed"

    def prepare_engine(self, pilot):
        return pilot.prepare_engine_colab()

    def server_cmd(self, eng, model, path, port, help_flags):
        cmd = [eng["server"], "-m", str(path), "-ngl", "99", "-c", "16384", "-np", "2", "-fa", "on", "--host", "127.0.0.1",
               "--port", str(port), "--seed", "1"]
        if help_flags.get("--no-webui"):
            cmd.append("--no-webui")
        if model.get("gemma"):
            cmd += ["--jinja", "--chat-template-kwargs", '{"enable_thinking": false}']
        return cmd

    def smi_fields(self):
        """Probe once; fall back to the v2 query if the extended one is rejected."""
        ext = "memory.used,clocks.sm,temperature.gpu,utilization.gpu,clocks.max.sm,power.draw,clocks_throttle_reasons.active"
        base = "memory.used,clocks.sm,temperature.gpu,utilization.gpu"
        for f in (ext, base):
            p = subprocess.run(f"nvidia-smi --query-gpu={f} --format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                return f
        return None

    def smi_sample(self, fields):
        p = subprocess.run(f"nvidia-smi --query-gpu={fields} --format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
        return [x.strip() for x in p.stdout.strip().split(",")]

    def gpu_name(self):
        return subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", shell=True,
                              capture_output=True, text=True).stdout.strip()

    def hard_kill(self):
        try:
            os.killpg(os.getpgid(0), signal.SIGKILL)
        finally:
            os._exit(3)

    def after_model(self, path):
        subprocess.run(f"rm -f {path}", shell=True)

    def pkill_servers(self):
        subprocess.run("pkill -f llama-server", shell=True)

    def stray_servers(self):
        return subprocess.run("pgrep -af llama-server", shell=True, capture_output=True, text=True).stdout.strip()[:400]


class Smi(threading.Thread):
    def __init__(self, hooks, fields, path):
        super().__init__(daemon=True)
        self.hooks, self.fields, self.path, self.stop_, self.peak = hooks, fields, path, False, 0

    def run(self):
        with open(self.path, "w") as f:
            cols = ["mem_mib", "sm_mhz", "temp_c", "util", "sm_max_mhz", "power_w", "throttle"][: len((self.fields or "").split(","))]
            f.write("t," + ",".join(cols) + "\n")
            while not self.stop_:
                try:
                    o = self.hooks.smi_sample(self.fields) if self.fields else []
                    m = int(o[0])
                    self.peak = max(self.peak, m)
                    f.write(f"{time.time():.0f}," + ",".join(o) + "\n")
                    f.flush()
                except Exception:
                    pass
                time.sleep(1)


class Pilot:
    def __init__(self, header, hooks=None, work="/content/work", root="/content/exp", zip_path="/content/pilot_d_out.zip", clock=time.time):
        self.H = header
        self.hooks = hooks or Hooks()
        self.work, self.root, self.zip_path = Path(work), Path(root), Path(zip_path)
        self.clock = clock
        self.t0 = clock()
        self.B = header["budget"]
        self.R = {"header_summary": {k: header.get(k) for k in ("experiment", "kind", "continuation", "label", "platform", "device", "seed", "git",
                                                                  "config_sha256", "plan_sha256", "continuation_plan_sha256", "approval_original",
                                                                  "approval_continuation", "builder_sha256", "script_sha256")},
                  "started_utc": time.strftime("%F %T", time.gmtime()), "models": {}}
        self.out = None
        self.run = None
        self.DL = {}
        self.lock = threading.RLock()
        self.zip_lock = threading.Lock()
        self.save_lock = threading.Lock()   # save() is called from the main, download, worker and watchdog threads
        self.deadman_path = Path(header.get("deadman_path") or "/content/deadman_armed.json")
        self.stop_all = threading.Event()
        self.state_model = None
        self.smi_fields = None
        self.stdout_log = "/content/pilot_v3.log"
        self.R["runtime_uptime_s_at_start"] = self.read_uptime()
        self.work.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def read_uptime():
        """Seconds since boot of the runtime, a proxy for 'allocated this long before the script started'. None off Linux."""
        try:
            return float(Path("/proc/uptime").read_text().split()[0])
        except Exception:  # noqa: BLE001
            return None

    # time
    def elapsed(self):
        return self.clock() - self.t0

    def left(self):
        return self.B["script_deadline_s"] - self.elapsed()

    def soft_left(self):
        """Seconds until no new request may start (deadline minus the in flight tail allowance)."""
        return self.B["script_deadline_s"] - self.B["request_timeout_s"] - self.elapsed()

    def log(self, *a):
        print(f"[{self.elapsed():7.1f}s]", *a, flush=True)

    # persistence
    def update_state(self, **values):
        with self.lock:
            self.R.update(values)

    def set_model(self, mid, result):
        with self.lock:
            self.R["models"][mid] = result

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.R)

    def save(self):
        """Serialize under the same lock used by every state writer, then atomically replace the file.

        Download records are built privately and published once; no encoder iterates a live download dict.
        Hold the lock through replacement so an older snapshot cannot overwrite a newer save.
        """
        with self.lock, self.save_lock:
            self.R["elapsed_s"] = round(self.elapsed(), 1)
            if self.out is None:
                return
            text = json.dumps(self.R, indent=1, default=str)
            tmp = self.out / "state.json.tmp"
            tmp.write_text(text)
            tmp.replace(self.out / "state.json")

    # deadline failsafe
    def watchdog(self):
        warned = False
        while not self.stop_all.wait(self.B.get("watchdog_poll_s", 5)):
            if not warned and self.elapsed() > 120:
                warned = True
                self.update_state(deadman_armed_at_120s=self.deadman_path.exists())
                if not self.R["deadman_armed_at_120s"]:
                    self.log(f"WARNING deadman not armed ({self.deadman_path} missing). Run the deadman cell now (required step).")
            if self.left() <= 0:
                with self.lock:
                    self.R["deadline_hit"] = True
                    self.R["deadline_note"] = f"hard deadline {self.B['script_deadline_s']}s reached; process group killed"
                    self.R["pilot_verdict"] = self.pilot_verdict()
                try:
                    self.save()
                    if self.run is not None:
                        p = self.run.dir / "run.json"
                        rec = json.loads(p.read_text())
                        rec["status"] = "error: hard_deadline_killed"
                        rec["pilot_verdict"] = self.R["pilot_verdict"]
                        rec["metrics"] = {**rec.get("metrics", {}), "pilot_verdict": self.R["pilot_verdict"], "state_at_kill": self.snapshot()}
                        p.write_text(json.dumps(rec, indent=1, default=str))
                except Exception:
                    pass
                self.log("HARD DEADLINE reached, writing zip and COLLECT_READY, then killing process group")
                # Ensure zip and COLLECT_READY are written even if finish_zip fails internally
                zip_written = False
                try:
                    self.finish_zip()
                    zip_written = True
                except Exception as e:  # noqa: BLE001
                    self.log("finish_zip failed at deadline:", repr(e))
                # Fallback: write minimal COLLECT_READY if zip failed
                if not zip_written and self.out is not None:
                    try:
                        ready = {"zip": str(self.zip_path), "sha256": None, "elapsed_s": round(self.elapsed(), 1),
                                 "deadline_hit": True, "run_dir": str(self.out), "zip_failed": True, "pilot_verdict": "FAIL"}
                        (self.out / "COLLECT_READY").write_text(json.dumps(ready))
                        self.log("FALLBACK COLLECT_READY written (zip failed)")
                    except Exception as e2:  # noqa: BLE001
                        self.log("FALLBACK COLLECT_READY also failed:", repr(e2))
                self.hooks.hard_kill()
                return

    # replica tree and expkit
    def bootstrap_replica(self):
        for rel, ent in self.H["files"].items():
            data = base64.b64decode(ent["b64"])
            assert hashlib.sha256(data).hexdigest() == ent["sha256"], f"embedded file hash mismatch {rel}"
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        mod = load_module_from(self.root / "src" / "expkit.py", f"expkit_{id(self)}")
        git = {**self.H["git"], "source": "embedded_by_builder_no_git_on_runtime"}
        mod.git_state = lambda: git
        return mod

    # data
    def select_questions(self):
        import numpy as np
        pf = self.work / "mini_dev_sqlite.jsonl"
        self.hooks.fetch(self.H["prompt"]["url"], pf, 120)
        got = sha256_file(pf)
        self.update_state(prompt_sha256=got)
        assert got == self.H["prompt"]["sha256"], "prompt file hash mismatch"
        items = [json.loads(line) for line in open(pf)]
        items.sort(key=lambda r: int(r["question_id"]))
        n = self.H["pilot_n"]
        ids = sorted(np.random.default_rng(self.H["seed"]).choice(len(items), n, replace=False).tolist())
        sub = [items[i] for i in ids]
        qids = [int(s["question_id"]) for s in sub]
        assert qids == [int(x) for x in self.H["expected_question_ids"]], "pilot question ids differ from pilot c"
        self.update_state(pilot_question_ids=qids)
        return sub

    def todo_for(self, model_id, sub):
        done = set(int(x) for x in self.H["resume"].get(model_id, {}).get("done_ids", []))
        return [it for it in sub if int(it["question_id"]) not in done], len(done)

    # downloads, only for models that have work
    def hf_url(self, m):
        return f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"

    def download_models(self, models):
        for m in models:
            d = {"status": "pending"}
            t = time.time()
            try:
                url = self.hf_url(m)
                d["etag"] = self.hooks.head_etag(url)
                expected = (self.H.get("expected_sha256") or {}).get(m["id"])
                d["expected_sha256_pinned"] = expected
                dest = self.work / m["file"]
                reused = dest.exists() and dest.stat().st_size > self.hooks.min_reuse_bytes
                if reused:
                    self.log("reuse existing file (sha256 checked below)", dest)
                else:
                    self.hooks.fetch(url, dest, self.left())
                d["size"] = dest.stat().st_size
                d["sha256"] = sha256_file(dest)
                if reused and not self.sha_ok(d):
                    # a partial or stale file from an earlier session: delete it and fetch once more
                    d["reused_file_rejected_sha256"] = d["sha256"]
                    dest.unlink()
                    self.hooks.fetch(url, dest, self.left())
                    d["size"] = dest.stat().st_size
                    d["sha256"] = sha256_file(dest)
                d["download_sec"] = round(time.time() - t, 1)
                d["sha_matches_hf_lfs_etag"] = (d["etag"] == d["sha256"]) if d["etag"] else None
                d["sha_matches_pinned"] = (d["sha256"] == expected) if expected else None
                why = self.sha_problem(d)
                if why:
                    raise RuntimeError(why)
                d["path"] = str(dest)
                d["status"] = "ready"
            except Exception as e:  # noqa: BLE001
                d["status"] = "error"
                d["error"] = str(e)[:300]
            self.log("download", m["id"], json.dumps({k: v for k, v in d.items() if k != "path"}))
            with self.lock:
                self.DL[m["id"]] = d
                self.R["downloads"] = dict(self.DL)
                self.save()

    @staticmethod
    def sha_problem(d):
        """None when the file is acceptable. Fail closed: a mismatch or a missing reference is a problem."""
        ref = [x for x in (d.get("etag"), d.get("expected_sha256_pinned")) if x]
        if not ref:
            return "no reference sha256 (HF etag unavailable and none pinned): refusing to run an unverified model file"
        bad = [x for x in ref if x != d.get("sha256")]
        if bad:
            return f"sha256 {d.get('sha256')} differs from reference {bad[0]} (etag or pinned pilot b/c value)"
        return None

    def sha_ok(self, d):
        return self.sha_problem(d) is None

    # engine
    def prepare_engine_colab(self):
        res = {}
        A = self.H["assets"]
        for name, a in A.items():
            dest = self.work / os.path.basename(a["url"])
            self.hooks.fetch(a["url"], dest, self.B["engine_s"])
            got = sha256_file(dest)
            assert got == a["sha256"], f"sha256 mismatch {name}: {got}"
            res[name] = {"sha256": got, "size": dest.stat().st_size}
            self.log("verified", name, got[:16])
        (self.work / "llama").mkdir(exist_ok=True)
        (self.work / "cudart").mkdir(exist_ok=True)
        for name, sub in (("llama", "llama"), ("cudart", "cudart")):
            subprocess.run(["tar", "-xzf", str(self.work / os.path.basename(A[name]["url"])), "-C", str(self.work / sub)], check=True)
        srv = subprocess.run(f"find {self.work}/llama -name llama-server -type f", shell=True, capture_output=True, text=True).stdout.strip().splitlines()[0]
        bindir = os.path.dirname(srv)
        n = 0
        for root, _, files in os.walk(self.work / "cudart"):
            for f in files:
                if ".so" in f:
                    subprocess.run(["cp", "-L", os.path.join(root, f), bindir + "/"])
                    n += 1
        os.chmod(srv, 0o755)
        env = {**os.environ, "LD_LIBRARY_PATH": f"{bindir}:{os.environ.get('LD_LIBRARY_PATH', '')}",
               "CUDA_CACHE_PATH": f"{self.work}/cuda_cache", "CUDA_CACHE_MAXSIZE": "4294967296"}
        ldd = subprocess.run(["ldd", f"{bindir}/libggml-cuda.so"], capture_output=True, text=True, env=env).stdout
        missing = [x.strip() for x in ldd.splitlines() if "not found" in x]
        ver = subprocess.run([srv, "--version"], capture_output=True, text=True, env=env)
        helptxt = subprocess.run([srv, "--help"], capture_output=True, text=True, env=env)
        h = helptxt.stdout + helptxt.stderr
        (self.out / "llama_server_help.txt").write_text(h)
        flags = {f: (f in h) for f in ("--no-webui", "--jinja", "--chat-template-kwargs", "--flash-attn", "-fa", "--parallel", "--ctx-size", "--seed", "--cache-prompt")}
        res.update(bindir=bindir, server=srv, cudart_libs_copied=n, ldd_missing=missing, version=(ver.stdout + ver.stderr).strip()[-400:], help_flags=flags)
        assert not [m_ for m_ in missing if "libcuda.so" not in m_], f"missing libs {missing}"
        return res, env

    # HTTP
    def post(self, port, path, body, timeout):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

    # one model
    def run_model(self, m, todo, n_done_before, sub, eng, env, port):
        mid = m["id"]
        mb = self.B["models"][mid]
        res = {"id": mid, "resumed_done": n_done_before, "todo": len(todo), "budget": mb, "port": port}
        self.state_model = mid
        t = time.time()
        while self.DL.get(mid, {}).get("status") not in ("ready", "error"):
            if time.time() - t > mb["download_wait_s"] or self.left() < self.B.get("download_min_left_s", 60):
                res["dropped"] = "download wait budget exceeded"
                return res
            time.sleep(self.B.get("poll_s", 3))
        res["download_wait_sec"] = round(time.time() - t, 1)
        d = self.DL[mid]
        if d["status"] != "ready":
            res["dropped"] = "download failed: " + d.get("error", "")
            return res
        path = d["path"]
        res.update(file_gb=round(d["size"] / 1e9, 2), sha256=d["sha256"], sha_matches_hf_lfs_etag=d.get("sha_matches_hf_lfs_etag"))
        cmd = self.hooks.server_cmd(eng, m, path, port, eng["help_flags"])
        res["cmd"] = " ".join(str(c) for c in cmd[1:])
        res["gpu_mem_baseline_mib"] = self.gpu_mem_used()   # parent CUDA context plus anything else on the device, before this server
        logf = open(self.out / f"server_{mid}.log", "w")
        smi = Smi(self.hooks, self.smi_fields, self.out / f"smi_{mid}.csv")
        srv = None
        try:
            smi.start()
            t = time.time()
            ready = False
            tried_ports = []
            for attempt in range(2):
                # A server that exits during load (bind failure on a port another process took, bad start) is retried once on the next
                # free candidate port; a server that is merely slow is not restarted. The load budget covers both attempts.
                if attempt:
                    nxt = [p_ for p_ in self.H["ports"] if p_ not in tried_ports]
                    if not nxt or srv.poll() is None:
                        break
                    port, _busy = find_free_port(nxt)
                    cmd = self.hooks.server_cmd(eng, m, path, port, eng["help_flags"])
                    res["cmd"] = " ".join(str(c) for c in cmd[1:])
                    res["port"] = port
                    res["server_restarted_after_exit_rc"] = srv.poll()
                tried_ports.append(port)
                srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
                while time.time() - t < mb["load_s"] and self.left() > 5:
                    time.sleep(self.B.get("health_poll_s", 2))
                    if srv.poll() is not None:
                        break
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
                        ready = True
                        break
                    except Exception:
                        pass
                if ready or srv.poll() is None:
                    break
            res["load_sec"] = round(time.time() - t, 1)
            res["ready"] = ready
            if not ready:
                res["dropped"] = f"server not ready within load budget {mb['load_s']}s (rc={srv.poll()})"
                logf.flush()
                res["server_log_tail"] = Path(self.out / f"server_{mid}.log").read_text()[-600:]
                return res
            res["vram_after_load_mib"] = smi.peak
            if self.B.get("require_gpu", True):
                chk = self.gpu_execution_check()
                res["gpu_check"] = chk
                if not chk["passed"]:
                    # Fail fast: no request is made, the finally block below kills the server, pilot_verdict reads "dropped" as FAIL.
                    res["dropped"] = "gpu execution check failed: memory.used is 0 or unreadable after load, no model request was made"
                    return res
            try:
                r = self.post(port, "/apply-template", {"messages": [{"role": "user", "content": sub[0]["prompt"]}]}, 60)
                p = r.get("prompt", "")
                (self.out / f"rendered_{mid}.txt").write_text(p[:3000] + "\n...\n" + p[-1500:])
            except Exception as e:  # noqa: BLE001
                res["apply_template_err"] = str(e)[:200]
            genpath = self.out / f"gen_{mid}.jsonl"
            genpath.write_text("")
            rows = []
            it_iter = iter(todo)
            gen_start = time.time()
            stop_reason = {}
            server = srv

            def next_item():
                with self.lock:
                    if self.stop_all.is_set():
                        stop_reason.setdefault("why", "global stop")
                        return None
                    if time.time() - gen_start >= mb["gen_s"]:
                        stop_reason.setdefault("why", "model generation budget")
                        return None
                    if self.soft_left() <= 0:
                        stop_reason.setdefault("why", "global soft deadline")
                        return None
                    if server.poll() is not None:
                        stop_reason.setdefault("why", f"server exited rc={server.poll()}")
                        return None
                    return next(it_iter, None)

            def worker():
                while True:
                    it = next_item()
                    if it is None:
                        return
                    body = {"messages": [{"role": "user", "content": it["prompt"]}], "temperature": 0.0, "top_k": 1, "max_tokens": 1024,
                            "cache_prompt": False, "seed": self.H["seed"]}
                    t1 = time.time()
                    try:
                        r = self.post(port, "/v1/chat/completions", body, self.B["request_timeout_s"])
                        ch = r["choices"][0]
                        msg = ch["message"]
                        reply = msg.get("content") or ""
                        sql, st = extract_sql(reply, ch.get("finish_reason", "stop"))
                        row = {"question_id": it["question_id"], "db_id": it["db_id"], "reply": reply, "reasoning": (msg.get("reasoning_content") or "")[:500],
                               "finish": ch.get("finish_reason"), "sql": sql, "extract": st, "usage": r.get("usage"), "timings": r.get("timings"),
                               "wall_s": time.time() - t1, "session": self.H["label"]}
                    except Exception as e:  # noqa: BLE001
                        row = {"question_id": it["question_id"], "db_id": it["db_id"], "error": str(e)[:300], "wall_s": time.time() - t1, "session": self.H["label"]}
                    with self.lock:
                        rows.append(row)
                        with open(genpath, "a") as f:
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                        self.R["models"][mid] = {**res, "rows_so_far": len(rows)}
                        self.save()

            with ThreadPoolExecutor(2) as ex:
                list(ex.map(lambda _: worker(), range(2)))
            res["gen_wall_sec"] = round(time.time() - gen_start, 1)
            res["stopped_early"] = stop_reason.get("why")
            res["complete"] = len(rows) == len(todo) and all("error" not in r for r in rows)
            res.update(summarize_rows(rows))
            res["peak_vram_mib"] = smi.peak
            base = res.get("gpu_mem_baseline_mib")
            res["peak_vram_net_of_baseline_mib"] = (smi.peak - base) if (base is not None and smi.peak) else None
            return res
        finally:
            smi.stop_ = True
            if srv is not None:
                try:
                    if srv.poll() is None:
                        srv.terminate()
                        try:
                            srv.wait(self.B.get("teardown_s", 30))
                        except Exception:  # noqa: BLE001
                            srv.kill()
                            try:
                                srv.wait(10)   # the next server must not start while this one still holds the port and VRAM
                            except Exception:  # noqa: BLE001
                                pass
                except Exception:  # noqa: BLE001
                    pass
            try:
                logf.close()
            except Exception:  # noqa: BLE001
                pass
            if smi.is_alive():
                smi.join(3)
            if res.get("ready"):
                try:
                    self.hooks.after_model(path)
                except Exception:  # noqa: BLE001
                    pass

    def gpu_mem_used(self):
        """Device wide memory.used in MiB right now, or None when nvidia-smi is not queryable."""
        if not self.smi_fields:
            return None
        try:
            return int(self.hooks.smi_sample(self.smi_fields)[0])
        except Exception:  # noqa: BLE001
            return None

    def gpu_execution_check(self, poll_s=5.0):
        """After load and before the first request: allocated GPU memory.used must read above 0 MiB (retry up to poll_s for a late driver
        report). An unreadable nvidia-smi fails. The readings go into run.json under the model's gpu_check."""
        begin = time.time()
        readings = []
        while True:
            v = self.gpu_mem_used()
            readings.append(v)
            if (v or 0) > 0 or time.time() - begin >= poll_s:
                break
            time.sleep(1)
        return {"passed": (v or 0) > 0, "memory_used_mib": v, "readings": readings, "elapsed_s": round(time.time() - begin, 1)}

    # main
    def main_work(self, run):
        self.run = run
        self.out = run.dir
        self.update_state(run_id=run.run_id)
        run.metrics["approval_continuation"] = self.H.get("approval_continuation")
        run.metrics["approval_original"] = self.H.get("approval_original")
        h = self.hooks
        gpu = h.gpu_name()
        self.update_state(gpu=gpu, gpu_is_t4=bool(re.fullmatch(
            r"Tesla T4,\s*15\d{3} MiB,\s*[^,\n]+", (gpu or "").strip(), re.I)))
        if self.B.get("require_gpu", True):
            if not self.R["gpu_is_t4"]:
                # Fail closed (skeptic M1): another accelerator burns CU faster than cu_cap_pilot_d assumes and would give a speed
                # measurement for the wrong device. Nothing is downloaded or started; run_all still writes the zip and COLLECT_READY.
                self.update_state(refused=f"GPU is not a Tesla T4 (15 GiB): {gpu!r}. Nothing was started. Delete the runtime now.")
                self.log("REFUSED:", self.R["refused"])
                self.update_state(finished=True)
                self.save()
                return
        self.update_state(nproc=os.cpu_count())
        self.update_state(stray_servers_at_start=h.stray_servers())
        self.smi_fields = h.smi_fields()
        self.update_state(smi_fields=self.smi_fields)
        self.update_state(gpu_mem_baseline_first_mib=self.gpu_mem_used())   # before the first llama-server start; includes this process' CUDA context
        port, busy = find_free_port(self.H["ports"])
        self.update_state(port=port, ports_busy=busy)
        self.save()
        sub = self.select_questions()
        plan = []
        for m in self.H["models"]:
            todo, n_done = self.todo_for(m["id"], sub)
            plan.append((m, todo, n_done))
            self.set_model(m["id"], {"id": m["id"], "todo": len(todo), "resumed_done": n_done})
        self.update_state(run_order=[m["id"] for m, _, _ in plan])
        self.save()
        active = [(m, todo, nd) for m, todo, nd in plan if todo]
        for m, todo, nd in plan:
            if not todo:
                self.set_model(m["id"], {"id": m["id"], "skipped": "nothing to do, all rows already complete in the resume source",
                                             "resumed_done": nd, "resume_source": self.H["resume"].get(m["id"], {}).get("source_file"),
                                             "resume_source_sha256": self.H["resume"].get(m["id"], {}).get("source_sha256")})
        if not active:
            self.update_state(finished=True)
            return
        with self.lock:
            self.DL.update({m["id"]: {"status": "pending"} for m, _, _ in active})
        # downloads in the order models will run, overlapping engine preparation and generation
        threading.Thread(target=self.download_models, args=([m for m, _, _ in active],), daemon=True).start()
        t = time.time()
        eng, env = h.prepare_engine(self)
        eng["prepare_sec"] = round(time.time() - t, 1)
        self.update_state(engine=eng)
        self.save()
        self.log("engine ready", json.dumps({k: v for k, v in eng.items() if k != "help_flags"})[:500])
        for m, todo, nd in active:
            if self.left() < self.B["min_left_to_start_model_s"]:
                self.set_model(m["id"], {"id": m["id"], "skipped": f"only {round(self.left())}s left, below {self.B['min_left_to_start_model_s']}s"})
                self.save()
                continue
            try:
                port, busy = find_free_port(self.H["ports"])   # re-picked before every server start, recorded per model
                with self.lock:
                    self.R.setdefault("ports_used", {})[m["id"]] = {"port": port, "busy": busy}
                self.set_model(m["id"], self.run_model(m, todo, nd, sub, eng, env, port))
            except Exception:  # noqa: BLE001
                self.set_model(m["id"], {"id": m["id"], "error": traceback.format_exc()[-800:]})
            self.save()
            keys = ("load_sec", "gen_wall_sec", "complete", "stopped_early", "dropped", "peak_vram_mib", "decode_tps_mean", "slot_s_per_question",
                    "extract_counts", "overflow", "reasoning_nonempty", "error", "skipped")
            self.log("MODEL DONE", m["id"], json.dumps({k: v for k, v in self.R["models"][m["id"]].items() if k in keys}))
        self.update_state(total_sec=round(self.elapsed(), 1))
        self.update_state(finished=True)
        self.update_state(checks=self.checks())
        self.save()

    def checks(self):
        """Pilot assertions from the preregistration, recorded per model for this session only. They never abort a run."""
        out = {}
        for mid, r in self.snapshot()["models"].items():
            if "rows" not in r:
                continue
            out[mid] = {"overflow_zero": r.get("overflow") == 0, "reasoning_zero": r.get("reasoning_nonempty") == 0 and r.get("think_tag_in_reply") == 0,
                        "extract_rate_ge_95": (r.get("extract_rate") or 0) >= 0.95, "truncated_rate": r.get("truncated_rate"),
                        "complete": r.get("complete")}
        return out

    def pilot_verdict(self):
        """Pilot level verdict (skeptic M2). PASS only if the pilot achieved its purpose: every model with work has all its rows
        without error, the device is a T4, the hard deadline was not hit and no model was dropped, skipped or crashed.
        A FAIL is not rerun without new approval from Hari (plan 3.4)."""
        reasons = []
        if self.R.get("refused"):
            reasons.append("refused: " + self.R["refused"])
        if self.B.get("require_gpu", True) and not self.R.get("gpu_is_t4"):
            reasons.append(f"device is not a Tesla T4: {self.R.get('gpu')!r}")
        if self.R.get("deadline_hit"):
            reasons.append("hard deadline hit")
        if self.R.get("fatal"):
            reasons.append("fatal error")
        active = [m["id"] for m in self.H["models"] if self.todo_for(m["id"], [{"question_id": q} for q in self.H["expected_question_ids"]])[0]]
        if active != self.H.get("active_models"):
            reasons.append("active models differ from resume work")
        if not active:
            reasons.append("no active model in the header")
        if not self.R.get("finished"):
            reasons.append("run did not finish")
        for mid in active:
            r = self.R["models"].get(mid) or {}
            bad = [k for k in ("dropped", "skipped", "error") if k in r]
            if bad:
                reasons.append(f"{mid}: {', '.join(bad)} ({str(r.get(bad[0]))[:80]})")
            elif not self.R.get("refused"):
                expected = len(self.todo_for(mid, [{"question_id": q} for q in self.H["expected_question_ids"]])[0])
                if r.get("complete") is not True or r.get("errors") != 0 or r.get("rows") != expected or r.get("todo") != expected:
                    reasons.append(f"{mid}: {r.get('rows')} rows of {r.get('todo')}, {r.get('errors')} errors, complete={r.get('complete')}")
        return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons}

    def check_approval(self):
        """The continuation 1 line must be a real Hari line (word boundary regex) and be present in the embedded approval.md."""
        if self.H.get("dry_run"):
            raise SystemExit("BLOCKED: this is a dry run cell, it can never run compute")
        line = self.H.get("approval_continuation")
        if not line or not CONT_APPROVAL_RE.match(line.strip()):
            raise SystemExit("BLOCKED: header carries no continuation 1 approval line from Hari")
        emb = self.H["files"]["04-review/approval.md"]
        text = base64.b64decode(emb["b64"]).decode()
        if line.strip() not in [x.strip() for x in text.splitlines()]:
            raise SystemExit("BLOCKED: the continuation 1 approval line is not in the embedded 04-review/approval.md")

    def run_all(self):
        if self.hooks.use_process_group:
            try:
                os.setpgrp()
            except Exception:
                pass
        self.check_approval()
        threading.Thread(target=self.watchdog, daemon=True).start()
        try:
            mod = self.bootstrap_replica()
            # the continuation line goes into the config recorded in run.json (expkit itself would store only the 23 Nov line)
            cfg = {**self.H["config"], "approval_continuation": self.H["approval_continuation"], "approval_original": self.H.get("approval_original")}
            cfg_path = str(self.root / "configs" / self.H["config_name"])
            assert sha256_file(cfg_path) == self.H["config_sha256"], "replica config hash differs from the header"
            with mod.start_run(cfg, cfg_path, seed=self.H["seed"], tag="d") as run:
                try:
                    self.main_work(run)
                except BaseException:
                    self.update_state(fatal=traceback.format_exc()[-1500:])
                    raise
                finally:
                    try:
                        deadman = json.loads(self.deadman_path.read_text()) if self.deadman_path.exists() else None
                    except Exception:
                        deadman = "unreadable"
                    with self.lock:
                        self.R.update(total_sec=round(self.elapsed(), 1), deadman_armed_at_end=self.deadman_path.exists(),
                                      deadman_record=deadman)
                        self.R["pilot_verdict"] = self.pilot_verdict()
                        run.metrics.update(self.snapshot())
                        self.save()
        finally:
            self.stop_all.set()
            try:
                if self.run is not None:
                    self.reflect_verdict()
            finally:
                self.hooks.pkill_servers()
                self.finish_zip()

    def reflect_verdict(self):
        """run.json status must say whether the pilot achieved its purpose, not only that the process ended (skeptic M2)."""
        v = self.R.get("pilot_verdict") or {}
        p = self.run.dir / "run.json"
        rec = json.loads(p.read_text())
        if v.get("verdict") == "FAIL":
            rec["status"] = "pilot_fail: " + "; ".join(v.get("reasons", []))[:400]
        rec["pilot_verdict"] = v
        p.write_text(json.dumps(rec, indent=1, default=str))

    def finish_zip(self):
        """Zip the run directory and write COLLECT_READY. Safe to call twice (the deadline path and the normal path)."""
        if self.out is None:
            return
        with self.zip_lock:
            with zipfile.ZipFile(self.zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                for p in sorted(self.out.rglob("*")):
                    if p.is_file() and p.name != "COLLECT_READY":
                        z.write(p, p.relative_to(self.out.parent))
                if self.stdout_log and Path(self.stdout_log).exists():
                    z.write(self.stdout_log, f"{self.out.name}/stdout.log")
            ready = {"zip": str(self.zip_path), "sha256": sha256_file(self.zip_path), "elapsed_s": round(self.elapsed(), 1),
                     "deadline_hit": bool(self.R.get("deadline_hit")), "run_dir": str(self.out),
                     "pilot_verdict": (self.R.get("pilot_verdict") or {}).get("verdict"), "refused": self.R.get("refused")}
            (self.out / "COLLECT_READY").write_text(json.dumps(ready))
        self.log("COLLECT_READY", self.zip_path, f"deadline_hit={ready['deadline_hit']}", "(delete the runtime after copying this file)")


def get_header():
    if HEADER_JSON.strip() == HEADER_PLACEHOLDER:
        raise SystemExit("header not embedded: build with src/build_colab_v3.py")
    return json.loads(HEADER_JSON)


def main():
    H = get_header()
    H["script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest() if "__file__" in globals() else None
    pilot = Pilot(H)
    try:
        pilot.run_all()
    except SystemExit:
        raise
    except BaseException:
        pilot.update_state(fatal=traceback.format_exc()[-1500:])
        pilot.save()
        pilot.hooks.pkill_servers()
        raise


if __name__ == "__main__":
    main()
