"""Descriptive paired item bootstrap over D3 main runs (one seed). Not a registered primary test.
Usage: python 06-analysis/main_d3_paired_descriptive.py q7b q14b [g12b]  (run from the exp 2 root)"""
import glob, json, random, sys
ms = sys.argv[1:]
runs = {}
for m in ms:
    d = sorted(glob.glob(f"05-runs/*descriptive_main_scoring-s0-{m}-d3-*"))[-1]
    runs[m] = {r["question_id"]: r["correct"] for r in map(json.loads, open(d + "/scored.jsonl"))}
out = ["Descriptive paired comparison, D3, one seed, bootstrap B=5000 over items (seed 0). Not a registered primary test; no size monotonicity claim.",
       "EX: " + ", ".join(f"{m} {sum(runs[m].values())}/{len(runs[m])}" for m in ms)]
for i, a in enumerate(ms):
    for b in ms[:i]:
        ids = sorted(set(runs[a]) & set(runs[b]))
        d = [runs[a][k] - runs[b][k] for k in ids]
        rng = random.Random(0); n = len(d)
        bs = sorted(sum(rng.choice(d) for _ in d) / n for _ in range(5000))
        out.append(f"{a} - {b} (n={n}): diff {sum(d)/n:+.3f} CI95 [{bs[125]:+.3f},{bs[4874]:+.3f}] discordant {a} only {sum(x==1 for x in d)}, {b} only {sum(x==-1 for x in d)}")
open("06-analysis/main-d3-paired-descriptive-" + "-".join(ms) + ".txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
