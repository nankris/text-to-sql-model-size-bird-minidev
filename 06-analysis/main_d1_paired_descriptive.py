"""Descriptive paired item bootstrap over the four D1 n=100 main runs (one seed). Not a registered primary test."""
import glob, json, itertools, random
runs = {}
for m in ["q7b", "q14b", "ge4b", "g12b"]:
    d = sorted(glob.glob(f"05-runs/*descriptive_main_scoring-s0-{m}-d1-100"))[-1]
    runs[m] = {r["question_id"]: r["correct"] for r in map(json.loads, open(d + "/scored.jsonl"))}
ids = sorted(runs["q7b"]); assert all(sorted(runs[m]) == ids for m in runs)
out = ["Descriptive paired comparison, D1 n=100, one seed, bootstrap B=5000 over items (seed 0). Not a registered primary test; no size monotonicity claim.",
       "EX: " + ", ".join(f"{m} {sum(runs[m].values())}/100" for m in runs)]
for a, b in [("q14b","q7b"),("g12b","q14b"),("g12b","q7b"),("g12b","ge4b"),("ge4b","q7b"),("ge4b","q14b")]:
    d = [runs[a][i] - runs[b][i] for i in ids]
    rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(5000))
    out.append(f"{a} - {b}: diff {sum(d)/100:+.2f} CI95 [{bs[125]:+.2f},{bs[4874]:+.2f}] discordant {a} only {sum(x==1 for x in d)}, {b} only {sum(x==-1 for x in d)}")
open("06-analysis/main-d1-paired-descriptive-20261203b.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
