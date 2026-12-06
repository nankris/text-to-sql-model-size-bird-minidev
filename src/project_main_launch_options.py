"""CPU only projection of the main ladder under three launch options (1 Dec 2026). No platform calls, no accuracy.

Inputs are measured pilot wall_s per request at -np 2 (first 3 rows excluded as in select_kaggle_run), the launch
caps in configs/kaggle_redesign.json, and caps recorded by Hari. Writes 03-plan/main-launch-projection-20261201.json.
"""
from __future__ import annotations
import glob, json, math, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from main_reserve import split_main_jobs  # noqa: E402

SRC = {"q7b": "05-runs/kaggle-pilots/out/q7b-attempt3-20261130/exp2/05-runs/*/gen_q7b.jsonl",
       "q14b": "05-runs/colab-pilot-c/out/pilot_out/gen_q14b.jsonl",
       "ge4b": "05-runs/colab-pilot-d/e1-20261201/*/gen_ge4b.jsonl"}
LOAD_S = {"q7b": 138.3, "q14b": 42.0, "ge4b": 162.3, "g12b": 72.1, "q3b": 138.3}  # Colab pilot loads, q3b bounded by q7b


def rows(model):
    if model == "g12b":
        a = [json.loads(x) for x in open(ROOT / "05-runs/colab-pilot-c/out/pilot_out/gen_g12b.jsonl")]
        b = [json.loads(x) for x in open(glob.glob(str(ROOT / "05-runs/colab-pilot-d/e1-20261201/*/gen_g12b.jsonl"))[0])]
        r = {x["question_id"]: x for x in a + b}
        return [r[k] for k in sorted(r)]
    return [json.loads(x) for x in open(glob.glob(str(ROOT / SRC[model]))[0])]


def rates():
    out = {}
    for m in ("q7b", "q14b", "ge4b", "g12b"):
        r = rows(m)
        steady = r[3:]
        base = st.mean(x["wall_s"] for x in steady) / 2
        # 2048 token cap bound: every reply that stopped at 1024 tokens is assumed to run 1024 tokens longer at its own decode speed
        extra = [1024 / x["timings"]["predicted_per_second"] if x["finish"] == "length" and x.get("timings", {}).get("predicted_per_second") else 0 for x in steady]
        pess = st.mean(x["wall_s"] + e for x, e in zip(steady, extra)) / 2
        out[m] = dict(n=len(r), length_rows=sum(x["finish"] == "length" for x in r), s_per_item=round(base, 2),
                      s_per_item_2048_bound=round(pess, 2), load_s=LOAD_S[m])
    out["q3b"] = dict(out["q7b"], note="unmeasured, bounded by q7b")
    return out


def kaggle(rate_key, roster, n, gpus, margin, d1_ids, d3_ids, cfg):
    cfg = dict(cfg, allocated_gpu_count=gpus)
    rt = R
    jobs = []
    for m in roster:
        s = rt[m][rate_key] * margin
        jobs += split_main_jobs(cfg, m, "d1", d1_ids[:n], s)
        if m in ("q7b", "q14b", "g12b"):
            jobs += split_main_jobs(cfg, m, "d3", d3_ids, s)
    items = sum(len(j["ids"]) * rt[j["model"]][rate_key] * margin for j in jobs)
    return dict(jobs=len(jobs), reserved_billed_h=round(sum(j["quota_h"] for j in jobs), 2),
                expected_billed_h=round(sum((len(j["ids"]) * rt[j["model"]][rate_key] * margin + 600 + rt[j["model"]][("load_s")]) * gpus / 3600 for j in jobs), 2),
                expected_wall_h=round(sum(len(j["ids"]) * rt[j["model"]][rate_key] * margin + 600 + rt[j["model"]]["load_s"] for j in jobs) / 3600, 2),
                longest_job_wall_h=round(max(j["wall_cap_s"] for j in jobs) / 3600, 2))


def colab(rate_key, roster, n, cu_h=1.24):
    secs = 0.0
    sessions = 0
    for m in roster:
        k = n + (200 if m in ("q7b", "q14b", "g12b") else 0)
        secs += k * R[m][rate_key] * 1.10 + 100 + R[m]["load_s"] + 100
    h = secs / 3600
    sessions = max(2, math.ceil(h / 6))
    h += 0.25 * sessions
    return dict(wall_h=round(h, 2), sessions=sessions, cu=round(h * cu_h, 2))


if __name__ == "__main__":
    R = rates()
    cfg = json.loads((ROOT / "configs/kaggle_redesign.json").read_text())
    d1 = [json.loads(x)["question_id"] for x in open(ROOT / "data/baseline_inference__mini_dev_sqlite.jsonl")]
    d3 = [json.loads(x)["question_id"] for x in open(ROOT / "data/d3_subset200.jsonl")]
    rosters = {"ge4b+q7b+q14b+g12b": ("ge4b", "q7b", "q14b", "g12b"), "q7b+q14b+g12b": ("q7b", "q14b", "g12b"),
               "q3b+ge4b+q7b+q14b+g12b": ("q3b", "ge4b", "q7b", "q14b", "g12b")}
    res = {"rates": R, "kaggle_T4x2": {}, "kaggle_T4x1": {}, "colab": {}}
    for rn, ro in rosters.items():
        for n in (500, 400, 300, 200, 150, 100):
            for key in ("s_per_item", "s_per_item_2048_bound"):
                tag = f"{rn}|n={n}|{key}"
                res["kaggle_T4x2"][tag] = kaggle(key, ro, n, 2, 1.25, d1, d3, cfg)
                res["kaggle_T4x1"][tag] = kaggle(key, ro, n, 1, 1.25, d1, d3, cfg)
                res["colab"][tag] = colab(key, ro, n)
    Path(ROOT / "03-plan/main-launch-projection-20261201.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(R, indent=1))
    for rn in rosters:
        for n in (500, 400, 300, 200, 150, 100):
            for key in ("s_per_item", "s_per_item_2048_bound"):
                t = f"{rn}|n={n}|{key}"
                a, c = res["kaggle_T4x2"][t], res["colab"][t]
                print(f"{rn:24s} n={n:3d} {key[:12]:12s} K2x res {a['reserved_billed_h']:5.1f} exp {a['expected_billed_h']:5.1f} wall {a['expected_wall_h']:5.1f} jobs {a['jobs']:2d} | colab {c['wall_h']:5.1f}h {c['cu']:5.1f}CU")
