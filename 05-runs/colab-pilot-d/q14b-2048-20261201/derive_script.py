"""Derive the q14b only, 2048 token pilot script from colab-pilot-d/script_embedded.py (CPU only, no network).

Changes, nothing else: HEADER active_models ["q14b"], resume {} (fresh 40 ids, no reuse of pilot c rows), label,
budget (script_deadline_s 2100, runtime_wall_cap_s 2400, cu_cap_pilot_d 1.0, q14b windows; soft deadline 1860 s), the
budget_schedule field recomputed for the q14b only run, max_tokens 1024 -> 2048, and the GPU execution check (below).
The GPU execution check (a port of exp 2 kaggle_runner gpu_execution_check, Deviation 10) is a separate, textual patch
(GPU_CHECK_PATCH) that is the same change as the diff of src/colab_pilot_v3.py in commit history. Pass --no-gpu-check to derive the
schedule only variant, then diff the two outputs to see exactly the check and nothing else.
Usage: python3 -I derive_script.py <script_embedded.py> <out.py> [--no-gpu-check]
"""
import hashlib, json, sys

src, out = sys.argv[1], sys.argv[2]
WITH_GPU_CHECK = "--no-gpu-check" not in sys.argv[3:]

ANCHOR_1 = '''            res["vram_after_load_mib"] = smi.peak
'''
INSERT_1 = '''            if self.B.get("require_gpu", True):
                chk = self.gpu_execution_check()
                res["gpu_check"] = chk
                if not chk["passed"]:
                    # Fail fast: no request is made, the finally block below kills the server, pilot_verdict reads "dropped" as FAIL.
                    res["dropped"] = "gpu execution check failed: memory.used is 0 or unreadable after load, no model request was made"
                    return res
'''
ANCHOR_2 = '''    # main
    def main_work(self, run):'''
INSERT_2 = '''    def gpu_execution_check(self, poll_s=5.0):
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

'''


def apply_gpu_check(text):
    assert text.count(ANCHOR_1) == 1 and text.count(ANCHOR_2) == 1
    return text.replace(ANCHOR_1, ANCHOR_1 + INSERT_1).replace(ANCHOR_2, INSERT_2 + ANCHOR_2)


def schedule(B, ids):
    """Same arithmetic as worst_case_schedule in the runner."""
    t, steps = B["setup_s"], []
    for i, mid in enumerate(ids):
        mb = B["models"][mid]
        t0 = t
        t += mb["download_wait_s"] + mb["load_s"] + mb["gen_s"]
        gen_end = t
        if i < len(ids) - 1:
            t += B["request_timeout_s"] + B["teardown_s"]
        steps.append({"model": mid, "start_s": t0, "gen_window_closes_s": gen_end, "next_model_starts_s": t})
    soft = B["script_deadline_s"] - B["request_timeout_s"]
    return {"steps": steps, "sum_s": t, "soft_deadline_s": soft, "hard_deadline_s": B["script_deadline_s"], "slack_s": soft - t,
            "ok": t <= soft and B["script_deadline_s"] <= 2880 and B["script_deadline_s"] < B["runtime_wall_cap_s"]}

text = open(src).read()
marker = "HEADER_JSON = r'''"
i = text.index(marker) + len(marker)
j = text.index("'''", i)
H = json.loads(text[i:j])
H["active_models"] = ["q14b"]
H["resume"] = {}
H["label"] = "colab-pilot-q14b-2048"
B = H["budget"]
B["script_deadline_s"] = 2100
B["runtime_wall_cap_s"] = 2400
B["cu_cap_pilot_d"] = 1.0
B["models"]["q14b"] = {"download_wait_s": 120, "load_s": 90, "gen_s": 1110}
H["budget_schedule"] = schedule(B, ["q14b"])
new = text[:i] + json.dumps(H) + text[j:]
if WITH_GPU_CHECK:
    new = apply_gpu_check(new)
assert new.count('"max_tokens": 1024,') == 1
new = new.replace('"max_tokens": 1024,', '"max_tokens": 2048,')
open(out, "w").write(new)
t = B["setup_s"] + sum(B["models"]["q14b"].values())
print(json.dumps({"src_sha256": hashlib.sha256(text.encode()).hexdigest(), "out_sha256": hashlib.sha256(new.encode()).hexdigest(),
                  "sum_s": t, "soft_deadline_s": B["script_deadline_s"] - B["request_timeout_s"],
                  "slack_s": H["budget_schedule"]["slack_s"], "gpu_check": WITH_GPU_CHECK,
                  "ok": H["budget_schedule"]["ok"]}))
