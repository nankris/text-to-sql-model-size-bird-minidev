"""CPU only. Render D3 (2025-07-04 archive) prompts with the pinned template and schemas, and draw the
D3 subset (200, stratified by difficulty, numpy seed 0). Also checks that this renderer reproduces
the shipped D1 prompts byte for byte (renderer validity)."""
import json
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parents[1] / "data"
tpl = (D / "prompt_template.txt").read_text(encoding="utf-8")
sch = json.loads((D / "schemas_sqlite.json").read_text())


def render(r):
    block = (r["evidence"] + "\n" if r["evidence"] else "") + r["question"]
    return tpl.format(engine="SQLite", schema=sch[r["db_id"]], question_block=block)


d1 = [json.loads(l) for l in (D / "baseline_inference__mini_dev_sqlite.jsonl").read_text().splitlines()]
bad = [r["question_id"] for r in d1 if render(r) != r["prompt"]]
arch = json.loads((D / "archive__bird_mini_dev_2025-07-04__data__mini_dev_sqlite-00000-of-00001.json").read_text())
rng = np.random.default_rng(0)
sub = []
for diff, k in (("simple", 59), ("moderate", 100), ("challenging", 41)):  # proportional to 148/250/102 of 500, total 200
    pool = [r for r in arch if r["difficulty"] == diff]
    idx = sorted(rng.choice(len(pool), k, replace=False))
    sub += [pool[i] for i in idx]
sub.sort(key=lambda r: (r["db_id"], r["question_id"]))
out = [dict(r, prompt=render(r), dataset="d3_2025") for r in sub]
(D / "d3_subset200.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
print(json.dumps({"renderer_mismatch_on_d1": len(bad), "d3_n": len(out), "d3_difficulty": {k: sum(r["difficulty"] == k for r in out) for k in ("simple", "moderate", "challenging")}}))
