"""Colab T4 pilot for the text-to-SQL ladder (generation only; scoring happens later on the Mac CPU).
Self contained: extract code and model list are inline, the prompt file comes from the pinned HF dataset revision.
Outputs in /content/pilot_out/ (zipped to /content/pilot_out.zip).
Plan: build llama.cpp v1.0.0 for arch 75, then for q7b, q14b, g12b, ge4b run 40 D1 questions (numpy default_rng(1)
choice, file order) at -np 2, record speed, VRAM, overflow, truncation, extraction, thinking tokens.
Stop rule: no new model starts after 48 min of wall time since script start (0.8 h); the dropped models are logged.
"""
# Recovery audit, 2026-11-23: this legacy submission bypassed expkit and
# implemented an invalid post hoc model-only clock. Preserve it as evidence,
# not as an executable entry point. Future execution must use expkit.start_run
# with a reviewed launch-relative deadline and a vetted, pinned server.
raise SystemExit("ARCHIVED failed pilot: do not execute; see 05-runs/colab-pilot-a/recovery.md. Future runs must use src/expkit.py.")

import json, os, subprocess, sys, threading, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor

OUT = "/content/pilot_out"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
GUARD_S = 30 * 60   # models only: measured from the end of the build (the build took about 1 h on 2 vCPUs, not in the plan)
R = {"started": time.strftime("%F %T %Z")}
import re

FENCE = re.compile(r"```(?:sql|SQL|sqlite)?[ \t]*\n(.*?)```", re.S)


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


MODELS = [
    {"id": "q7b", "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "revision": "13fb94bfda8c8cf22497dc57b78f391a9acb426a", "file": "qwen2.5-coder-7b-instruct-q4_k_m.gguf"},
    {"id": "q14b", "repo": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", "revision": "d0a692ef765eefbf2fabb130b3cb2e8917e3d225", "file": "qwen2.5-coder-14b-instruct-q4_k_m.gguf"},
    {"id": "g12b", "repo": "unsloth/gemma-4-12b-it-GGUF", "revision": "fc034cfff751157913579611efad8462ac1be606", "file": "gemma-4-12b-it-Q4_K_M.gguf", "gemma": True},
    {"id": "ge4b", "repo": "unsloth/gemma-4-E4B-it-GGUF", "revision": "bfc15c382204943c3a8fff0c750b94ae2364d7a3", "file": "gemma-4-E4B-it-Q4_K_M.gguf", "gemma": True},
]
PROMPT_SHA = "b060ee9cb69be62a052f5e40367afeb2cf08f345f15ca318fd9a0f9bf52d53ef"


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def save():
    json.dump(R, open(f"{OUT}/pilot.json", "w"), indent=1)


def sh(cmd, timeout=3600, quiet=False):
    log("$", cmd[:180])
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if not quiet and (p.stdout.strip() or p.stderr.strip()):
        print((p.stdout + p.stderr)[-1200:], flush=True)
    return p


# ---------- build
def build():
    t = time.time()
    while sh("pgrep -f '[c]make --build'", quiet=True).returncode == 0:   # orphan build from an earlier launch of this script
        log("waiting for running cmake build"); time.sleep(15)
    if os.path.exists("/content/llama.cpp/build/bin/llama-server"):
        R["llama_commit"] = sh("cd /content/llama.cpp && git rev-parse HEAD", quiet=True).stdout.strip()
        R["build"] = {"ok": True, "sec": round(time.time() - t, 1), "reused": True}
        save(); return True
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    R["gpu"] = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", quiet=True).stdout.strip()
    R["nproc"] = os.cpu_count()
    sh("rm -rf /content/llama.cpp && git clone -q --branch v1.0.0 --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp")
    R["llama_commit"] = sh("cd /content/llama.cpp && git rev-parse HEAD", quiet=True).stdout.strip()
    p = sh("cd /content/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release "
           "-DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/content/pilot_out/cmake_cfg.log 2>&1; cmake --build build -j $(nproc) --target llama-server "
           ">/content/pilot_out/cmake_build.log 2>&1; tail -3 /content/pilot_out/cmake_build.log", timeout=2400)
    ok = os.path.exists("/content/llama.cpp/build/bin/llama-server")
    R["build"] = {"ok": ok, "sec": round(time.time() - t, 1)}
    save()
    return ok


# ---------- vram sampler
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
    req = urllib.request.Request(f"http://127.0.0.1:8080{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def run_model(m, items):
    from huggingface_hub import hf_hub_download
    mid = m["id"]
    res = {"id": mid}
    t = time.time()
    path = hf_hub_download(m["repo"], m["file"], revision=m["revision"], local_dir=f"/content/models/{mid}")
    res["download_sec"] = round(time.time() - t, 1)
    res["file_gb"] = round(os.path.getsize(path) / 1e9, 2)
    cmd = ["/content/llama.cpp/build/bin/llama-server", "-m", path, "-ngl", "99", "-c", "16384", "-np", "2", "-fa", "on",
           "--host", "127.0.0.1", "--port", "8080", "--no-webui"]
    if m.get("gemma"):
        cmd += ["--jinja", "--chat-template-kwargs", '{"enable_thinking": false}']
    logf = open(f"{OUT}/server_{mid}.log", "w")
    smi = Smi(f"{OUT}/smi_{mid}.csv"); smi.start()
    t = time.time()
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    ready = False
    for _ in range(600):
        time.sleep(2)
        if srv.poll() is not None:
            break
        try:
            urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3); ready = True; break
        except Exception:
            pass
    res["load_sec"] = round(time.time() - t, 1)
    res["ready"] = ready
    if not ready:
        res["error"] = "server not ready"; srv.kill(); smi.stop_ = True
        return res
    res["vram_after_load_mib"] = smi.peak
    # rendered prompt check (first item)
    try:
        r = post("/apply-template", {"messages": [{"role": "user", "content": items[0]["prompt"]}]}, 60)
        open(f"{OUT}/rendered_{mid}.txt", "w").write(r.get("prompt", "")[:3000] + "\n...\n" + r.get("prompt", "")[-1500:])
    except Exception as e:
        res["apply_template_err"] = str(e)[:200]
    rows = []
    lock = threading.Lock()

    def one(it):
        body = {"messages": [{"role": "user", "content": it["prompt"]}], "temperature": 0.0, "top_k": 1, "max_tokens": 1024,
                "cache_prompt": False}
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
        except Exception as e:
            row = {"question_id": it["question_id"], "db_id": it["db_id"], "error": str(e)[:300], "wall_s": time.time() - t1}
        with lock:
            rows.append(row)
            open(f"{OUT}/gen_{mid}.jsonl", "a").write(json.dumps(row) + "\n")
        return row

    open(f"{OUT}/gen_{mid}.jsonl", "w").close()
    t = time.time()
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, items))
    res["gen_wall_sec"] = round(time.time() - t, 1)
    res["n"] = len(rows)
    res["errors"] = sum(1 for r in rows if "error" in r)
    ok = [r for r in rows if "error" not in r]
    from collections import Counter
    res["extract_counts"] = dict(Counter(r["extract"] for r in ok))
    res["finish_counts"] = dict(Counter(r["finish"] for r in ok))
    pt = [r["usage"]["prompt_tokens"] for r in ok if r.get("usage")]
    ct = [r["usage"]["completion_tokens"] for r in ok if r.get("usage")]
    res["prompt_tokens_max"] = max(pt) if pt else None
    res["completion_tokens_mean"] = sum(ct) / len(ct) if ct else None
    res["overflow"] = sum(1 for r in ok if r.get("usage") and r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] > 8192)
    res["reasoning_nonempty"] = sum(1 for r in ok if r.get("reasoning"))
    res["think_tag_in_reply"] = sum(1 for r in ok if "<think>" in r["reply"] or "<|channel>" in r["reply"] or "thought" in r["reply"][:40].lower())
    tm = [r["timings"] for r in ok if r.get("timings")]
    if tm:
        res["decode_tps_mean"] = sum(x["predicted_per_second"] for x in tm) / len(tm)
        res["prefill_tps_mean"] = sum(x["prompt_per_second"] for x in tm) / len(tm)
    res["agg_completion_tps"] = sum(ct) / res["gen_wall_sec"] if ct else None
    res["peak_vram_mib"] = smi.peak
    smi.stop_ = True
    srv.terminate()
    try:
        srv.wait(30)
    except Exception:
        srv.kill()
    sh(f"rm -rf /content/models/{mid}", quiet=True)
    return res


def main():
    import numpy as np
    sh("pip install -q huggingface_hub 2>&1 | tail -1", quiet=True)
    from huggingface_hub import hf_hub_download
    import hashlib
    pf = hf_hub_download("birdsql/bird_mini_dev", "baseline_inference/mini_dev_sqlite.jsonl", repo_type="dataset",
                         revision="5b256b5a9c17478f06ed6912612e9a14d17065c8", local_dir="/content/d1")
    R["prompt_sha256"] = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    R["prompt_sha_ok"] = R["prompt_sha256"] == PROMPT_SHA
    items = [json.loads(l) for l in open(pf)]
    items.sort(key=lambda r: int(r["question_id"]))
    ids = sorted(np.random.default_rng(1).choice(len(items), 40, replace=False).tolist())
    sub = [items[i] for i in ids]
    R["pilot_question_ids"] = [s["question_id"] for s in sub]
    models = MODELS
    R["pip_hf"] = sh("pip freeze | grep -iE '^(huggingface[-_]hub|numpy)=='", quiet=True).stdout.strip().splitlines()
    if not build():
        R["fatal"] = "llama.cpp build failed"; save(); return
    R["models"] = {}
    TG = time.time()
    for m in models:
        if time.time() - TG > GUARD_S:
            R["models"][m["id"]] = {"skipped": "pilot wall guard 0.8 h"}; save(); continue
        try:
            R["models"][m["id"]] = run_model(m, sub)
        except Exception:
            R["models"][m["id"]] = {"error": traceback.format_exc()[-800:]}
        R["elapsed_s"] = round(time.time() - T0, 1)
        save()
        log("MODEL DONE", m["id"], json.dumps({k: v for k, v in R["models"][m["id"]].items() if k in ("gen_wall_sec", "peak_vram_mib", "decode_tps_mean", "extract_counts", "overflow", "reasoning_nonempty")}))
    R["total_sec"] = round(time.time() - T0, 1)
    save()
    sh("cd /content && zip -q -r pilot_out.zip pilot_out && ls -la pilot_out.zip")
    log("PILOT DONE")


main()
