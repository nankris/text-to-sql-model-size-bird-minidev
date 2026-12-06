"""Colab T4 pilot v2 for the text-to-SQL ladder (generation only; scoring happens later on the Mac CPU).

Replaces the archived src/colab_pilot.py. Differences, all recorded in 03-plan/preregistration.md (Deviation 2026-11-23 evening):
- engine: official prebuilt llama.cpp b12648 ubuntu-cuda-12.8 asset plus cudart asset, sha256 verified, no source build
- one hard launch-relative deadline (DEADLINE_S from script start, setup and downloads included); a watchdog kills the whole
  process group at the deadline, so nothing outlives the pilot
- model downloads run in a background thread (curl, pinned HF revision, x-linked-etag sha256 check) and overlap generation
- provenance record run.json (config sha, approval line, asset hashes, env freeze, nvidia-smi) written before any model work
Pilot design is unchanged: 40 D1 questions (numpy default_rng(1), sorted ids), -np 2, -c 16384, -fa on, greedy, 1024 new tokens.
"""
import hashlib, json, os, re, signal, subprocess, sys, threading, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

HEADER = json.loads(r'''__HEADER__''')
T0 = time.time()
DEADLINE_S = HEADER["deadline_s"]          # 48 min = 0.8 h pilot rule, measured from script start
OUT = "/content/pilot_out"
WORK = "/content/work"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
R = {"started_utc": time.strftime("%F %T", time.gmtime()), "header": HEADER, "models": {}}

ASSETS = {
    "llama": ("https://github.com/ggml-org/llama.cpp/releases/download/b12648/llama-b12648-bin-ubuntu-cuda-12.8-x64.tar.gz",
              "6b801ba0f920448edb87015d6f34e674f31d738cf2eb43769190315b646028e3"),
    "cudart": ("https://github.com/ggml-org/llama.cpp/releases/download/b12648/cudart-llama-b12648-bin-ubuntu-cuda-12.8-x64.tar.gz",
               "9a882bed2dfe05df7e6f4e50b41d4fba605b48a8df2283a8010bcc8dbc74196c"),
}
PROMPT_URL = ("https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/5b256b5a9c17478f06ed6912612e9a14d17065c8/"
              "baseline_inference/mini_dev_sqlite.jsonl")
PROMPT_SHA = "b060ee9cb69be62a052f5e40367afeb2cf08f345f15ca318fd9a0f9bf52d53ef"
MODELS = [
    {"id": "q7b", "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "revision": "13fb94bfda8c8cf22497dc57b78f391a9acb426a", "file": "qwen2.5-coder-7b-instruct-q4_k_m.gguf"},
    {"id": "q14b", "repo": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", "revision": "d0a692ef765eefbf2fabb130b3cb2e8917e3d225", "file": "qwen2.5-coder-14b-instruct-q4_k_m.gguf"},
    {"id": "g12b", "repo": "unsloth/gemma-4-12b-it-GGUF", "revision": "fc034cfff751157913579611efad8462ac1be606", "file": "gemma-4-12b-it-Q4_K_M.gguf", "gemma": True},
    {"id": "ge4b", "repo": "unsloth/gemma-4-E4B-it-GGUF", "revision": "bfc15c382204943c3a8fff0c750b94ae2364d7a3", "file": "gemma-4-E4B-it-Q4_K_M.gguf", "gemma": True},
]
FENCE = re.compile(r"```(?:sql|SQL|sqlite)?[ \t]*\n(.*?)```", re.S)
PORT = 18080  # 8080 is taken by the Colab runtime itself (pilot v2 run 1: bind failed on all four models)


def elapsed():
    return time.time() - T0


def left():
    return DEADLINE_S - elapsed()


def log(*a):
    print(f"[{elapsed():7.1f}s]", *a, flush=True)


def save():
    R["elapsed_s"] = round(elapsed(), 1)
    json.dump(R, open(f"{OUT}/pilot.json", "w"), indent=1, default=str)


def extract_sql(reply, finish_reason="stop"):
    """Copy of src/extract.py (frozen before any model output)."""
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


def sh(cmd, timeout=600, quiet=False, **kw):
    log("$", cmd[:200])
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=max(5, min(timeout, left())), **kw)
    if not quiet and (p.stdout.strip() or p.stderr.strip()):
        print((p.stdout + p.stderr)[-1200:], flush=True)
    return p


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------- hard deadline: kill the whole process group, including llama-server children
def watchdog():
    while True:
        time.sleep(5)
        if left() <= 0:
            R["deadline_hit"] = True
            R["deadline_note"] = f"hard deadline {DEADLINE_S}s reached; process group killed"
            save()
            log("HARD DEADLINE reached, killing process group")
            try:
                os.killpg(os.getpgid(0), signal.SIGKILL)
            finally:
                os._exit(3)


def start_group():
    try:
        os.setpgrp()
    except Exception:
        pass


# ---------- downloads
def head_etag(url):
    p = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True, timeout=60)
    etag = None
    for line in p.stdout.splitlines():
        if line.lower().startswith("x-linked-etag:"):
            etag = line.split(":", 1)[1].strip().strip('"')
    return etag


def hf_url(m):
    return f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"


DL = {}   # id -> dict(status, path, sec, sha, etag, size)


def download_all():
    for m in MODELS:
        d = DL[m["id"]] = {"status": "downloading"}
        t = time.time()
        try:
            url = hf_url(m)
            d["etag"] = head_etag(url)
            dest = f"{WORK}/{m['file']}"
            if os.path.exists(dest) and os.path.getsize(dest) > 10**9:
                log("reuse existing file (sha256 checked below)", dest)
            else:
                r = subprocess.run(["curl", "-fL", "--retry", "3", "--retry-delay", "5", "-o", dest, url], timeout=max(10, left()))
                assert r.returncode == 0, "curl failed"
            d["size"] = os.path.getsize(dest)
            d["download_sec"] = round(time.time() - t, 1)
            d["sha256"] = sha256_file(dest)
            d["sha_matches_hf_lfs_etag"] = (d["etag"] == d["sha256"]) if d["etag"] else None
            d["path"] = dest
            d["status"] = "ready"
        except Exception as e:  # noqa: BLE001
            d["status"] = "error"
            d["error"] = str(e)[:300]
        log("download", m["id"], json.dumps({k: v for k, v in d.items() if k != "path"}))
        R["downloads"] = DL
        save()


# ---------- engine
def prepare_engine():
    res = {}
    for name, (url, sha) in ASSETS.items():
        dest = f"{WORK}/{os.path.basename(url)}"
        r = subprocess.run(["curl", "-fL", "--retry", "3", "-o", dest, url], timeout=max(10, left()))
        assert r.returncode == 0, f"download failed {name}"
        got = sha256_file(dest)
        assert got == sha, f"sha256 mismatch {name}: {got}"
        res[name] = {"sha256": got, "size": os.path.getsize(dest)}
        log("verified", name, got[:16])
    os.makedirs(f"{WORK}/llama", exist_ok=True)
    os.makedirs(f"{WORK}/cudart", exist_ok=True)
    sh(f"tar -xzf {WORK}/llama-b12648-bin-ubuntu-cuda-12.8-x64.tar.gz -C {WORK}/llama", quiet=True)
    sh(f"tar -xzf {WORK}/cudart-llama-b12648-bin-ubuntu-cuda-12.8-x64.tar.gz -C {WORK}/cudart", quiet=True)
    srv = subprocess.run(f"find {WORK}/llama -name llama-server -type f", shell=True, capture_output=True, text=True).stdout.strip().splitlines()[0]
    bindir = os.path.dirname(srv)
    n = 0
    for root, _, files in os.walk(f"{WORK}/cudart"):
        for f in files:
            if ".so" in f:
                subprocess.run(["cp", "-L", os.path.join(root, f), bindir + "/"])
                n += 1
    os.chmod(srv, 0o755)
    env = {**os.environ, "LD_LIBRARY_PATH": f"{bindir}:{os.environ.get('LD_LIBRARY_PATH', '')}",
           "CUDA_CACHE_PATH": f"{WORK}/cuda_cache", "CUDA_CACHE_MAXSIZE": "4294967296"}
    ldd = subprocess.run(["ldd", f"{bindir}/libggml-cuda.so"], capture_output=True, text=True, env=env).stdout
    missing = [l.strip() for l in ldd.splitlines() if "not found" in l]
    ver = subprocess.run([srv, "--version"], capture_output=True, text=True, env=env)
    helptxt = subprocess.run([srv, "--help"], capture_output=True, text=True, env=env)
    h = helptxt.stdout + helptxt.stderr
    open(f"{OUT}/llama_server_help.txt", "w").write(h)
    flags = {f: (f in h) for f in ("--no-webui", "--jinja", "--chat-template-kwargs", "--flash-attn", "-fa", "--parallel", "--ctx-size", "--seed", "--cache-prompt")}
    res.update(bindir=bindir, server=srv, cudart_libs_copied=n, ldd_missing=missing, version=(ver.stdout + ver.stderr).strip()[-400:], help_flags=flags)
    assert not [m_ for m_ in missing if "libcuda.so" not in m_], f"missing libs {missing}"
    return res, env


class Smi(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.stop_, self.peak = path, False, 0

    def run(self):
        with open(self.path, "w") as f:
            f.write("t,mem_mib,sm_mhz,temp_c,util\n")
            while not self.stop_:
                o = subprocess.run("nvidia-smi --query-gpu=memory.used,clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader,nounits",
                                   shell=True, capture_output=True, text=True).stdout.strip().split(",")
                try:
                    m = int(o[0]); self.peak = max(self.peak, m)
                    f.write(f"{time.time():.0f},{m},{o[1].strip()},{o[2].strip()},{o[3].strip()}\n"); f.flush()
                except Exception:
                    pass
                time.sleep(1)


def post(path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=max(5, min(timeout, left()))).read())


def run_model(m, items, eng, env):
    mid = m["id"]
    res = {"id": mid}
    # wait for the background download of this model
    t = time.time()
    while DL.get(mid, {}).get("status") not in ("ready", "error"):
        if left() < 120:
            res["skipped"] = "deadline before download finished"
            return res
        time.sleep(3)
    res["download_wait_sec"] = round(time.time() - t, 1)
    d = DL[mid]
    if d["status"] != "ready":
        res["error"] = "download failed: " + d.get("error", "")
        return res
    path = d["path"]
    res["file_gb"] = round(d["size"] / 1e9, 2)
    res["sha256"] = d["sha256"]
    res["sha_matches_hf_lfs_etag"] = d.get("sha_matches_hf_lfs_etag")
    help_flags = eng["help_flags"]
    cmd = [eng["server"], "-m", path, "-ngl", "99", "-c", "16384", "-np", "2", "-fa", "on", "--host", "127.0.0.1", "--port", str(PORT), "--seed", "1"]
    if help_flags.get("--no-webui"):
        cmd.append("--no-webui")
    if m.get("gemma"):
        cmd += ["--jinja", "--chat-template-kwargs", '{"enable_thinking": false}']
    res["cmd"] = " ".join(cmd[1:])
    logf = open(f"{OUT}/server_{mid}.log", "w")
    smi = Smi(f"{OUT}/smi_{mid}.csv"); smi.start()
    t = time.time()
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    ready = False
    while left() > 5:
        time.sleep(2)
        if srv.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); ready = True; break
        except Exception:
            pass
    res["load_sec"] = round(time.time() - t, 1)
    res["ready"] = ready
    if not ready:
        res["error"] = f"server not ready (rc={srv.poll()})"
        srv.kill(); smi.stop_ = True
        return res
    res["vram_after_load_mib"] = smi.peak
    try:
        r = post("/apply-template", {"messages": [{"role": "user", "content": items[0]["prompt"]}]}, 60)
        p = r.get("prompt", "")
        open(f"{OUT}/rendered_{mid}.txt", "w").write(p[:3000] + "\n...\n" + p[-1500:])
    except Exception as e:  # noqa: BLE001
        res["apply_template_err"] = str(e)[:200]
    rows, lock = [], threading.Lock()
    genpath = f"{OUT}/gen_{mid}.jsonl"
    open(genpath, "w").close()

    def one(it):
        if left() < 10:
            return None
        body = {"messages": [{"role": "user", "content": it["prompt"]}], "temperature": 0.0, "top_k": 1, "max_tokens": 1024,
                "cache_prompt": False, "seed": 1}
        t1 = time.time()
        try:
            r = post("/v1/chat/completions", body)
            ch = r["choices"][0]
            msg = ch["message"]
            reply = msg.get("content") or ""
            sql, st = extract_sql(reply, ch.get("finish_reason", "stop"))
            row = {"question_id": it["question_id"], "db_id": it["db_id"], "reply": reply, "reasoning": (msg.get("reasoning_content") or "")[:500],
                   "finish": ch.get("finish_reason"), "sql": sql, "extract": st, "usage": r.get("usage"), "timings": r.get("timings"),
                   "wall_s": time.time() - t1}
        except Exception as e:  # noqa: BLE001
            row = {"question_id": it["question_id"], "db_id": it["db_id"], "error": str(e)[:300], "wall_s": time.time() - t1}
        with lock:
            rows.append(row)
            open(genpath, "a").write(json.dumps(row) + "\n")
        return row

    t = time.time()
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, items))
    res["gen_wall_sec"] = round(time.time() - t, 1)
    res["n"] = len(rows)
    res["errors"] = sum(1 for r in rows if "error" in r)
    ok = [r for r in rows if "error" not in r]
    res["extract_counts"] = dict(Counter(r["extract"] for r in ok))
    res["finish_counts"] = dict(Counter(r["finish"] for r in ok))
    pt = [r["usage"]["prompt_tokens"] for r in ok if r.get("usage")]
    ct = [r["usage"]["completion_tokens"] for r in ok if r.get("usage")]
    res["prompt_tokens_max"] = max(pt) if pt else None
    res["prompt_tokens_total"] = sum(pt) if pt else None
    res["completion_tokens_total"] = sum(ct) if ct else None
    res["completion_tokens_mean"] = sum(ct) / len(ct) if ct else None
    res["overflow"] = sum(1 for r in ok if r.get("usage") and r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] > 8192)
    res["reasoning_nonempty"] = sum(1 for r in ok if r.get("reasoning"))
    res["think_tag_in_reply"] = sum(1 for r in ok if "<think>" in r["reply"] or "<|channel>" in r["reply"] or "thought" in r["reply"][:40].lower())
    tm = [r["timings"] for r in ok if r.get("timings")]
    if tm:
        res["decode_tps_mean"] = sum(x["predicted_per_second"] for x in tm) / len(tm)
        res["prefill_tps_mean"] = sum(x["prompt_per_second"] for x in tm) / len(tm)
    res["agg_completion_tps"] = sum(ct) / res["gen_wall_sec"] if ct else None
    res["s_per_question_wall"] = res["gen_wall_sec"] / max(1, len(rows))
    res["peak_vram_mib"] = smi.peak
    smi.stop_ = True
    srv.terminate()
    try:
        srv.wait(30)
    except Exception:  # noqa: BLE001
        srv.kill()
    sh(f"rm -f {path}", quiet=True)
    return res


def main():
    start_group()
    threading.Thread(target=watchdog, daemon=True).start()
    import numpy as np
    np.random.seed(1)
    # provenance before any model work
    gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", quiet=True).stdout.strip()
    assert gpu, "no GPU visible"
    R["gpu"] = gpu
    R["nvidia_smi_full"] = sh("nvidia-smi", quiet=True).stdout
    R["nproc"] = os.cpu_count()
    R["python"] = sys.version.split()[0]
    R["numpy"] = np.__version__
    R["os_release"] = sh("grep PRETTY_NAME /etc/os-release", quiet=True).stdout.strip()
    R["pip_freeze_sha256"] = hashlib.sha256(sh("pip freeze", quiet=True).stdout.encode()).hexdigest()
    open(f"{OUT}/pip_freeze.txt", "w").write(sh("pip freeze", quiet=True).stdout)
    R["script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest() if "__file__" in globals() else None
    save()
    # prompts
    pf = f"{WORK}/mini_dev_sqlite.jsonl"
    r = subprocess.run(["curl", "-fL", "--retry", "3", "-o", pf, PROMPT_URL], timeout=120)
    assert r.returncode == 0
    R["prompt_sha256"] = sha256_file(pf)
    R["prompt_sha_ok"] = R["prompt_sha256"] == PROMPT_SHA
    assert R["prompt_sha_ok"], "prompt file hash mismatch"
    items = [json.loads(l) for l in open(pf)]
    items.sort(key=lambda r_: int(r_["question_id"]))
    ids = sorted(np.random.default_rng(1).choice(len(items), 40, replace=False).tolist())
    sub = [items[i] for i in ids]
    R["pilot_question_ids"] = [s["question_id"] for s in sub]
    save()
    # downloads in background while the engine is prepared
    threading.Thread(target=download_all, daemon=True).start()
    t = time.time()
    eng, env = prepare_engine()
    eng["prepare_sec"] = round(time.time() - t, 1)
    R["engine"] = eng
    save()
    log("engine ready", json.dumps({k: v for k, v in eng.items() if k != "help_flags"})[:600], eng["help_flags"])
    for m in MODELS:
        if left() < 180:
            R["models"][m["id"]] = {"skipped": "pilot deadline (0.8 h from launch)"}
            save(); continue
        try:
            R["models"][m["id"]] = run_model(m, sub, eng, env)
        except Exception:  # noqa: BLE001
            R["models"][m["id"]] = {"error": traceback.format_exc()[-800:]}
        save()
        log("MODEL DONE", m["id"], json.dumps({k: v for k, v in R["models"][m["id"]].items() if k in ("load_sec", "gen_wall_sec", "peak_vram_mib", "decode_tps_mean", "prefill_tps_mean", "extract_counts", "overflow", "reasoning_nonempty", "error", "skipped")}))
    R["total_sec"] = round(elapsed(), 1)
    R["finished"] = True
    save()
    subprocess.run("pkill -f llama-server", shell=True)
    sh(f"cd /content && zip -q -r pilot_out.zip pilot_out && ls -la pilot_out.zip")
    log("PILOT DONE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        R["fatal"] = traceback.format_exc()[-1500:]
        save()
        subprocess.run("pkill -f llama-server", shell=True)
        raise
