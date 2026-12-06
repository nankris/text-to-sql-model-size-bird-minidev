# Exp 2 pilot d result (collector, 2026-11-26)

Pilot only. n = 40 BIRD Mini-Dev questions, one seed, greedy. These are harness and timing checks, not ladder results.

Run: colab-pilot-d, Tesla T4, llama.cpp b12648 CUDA, 11:44 to 12:05 IST (1234 s script wall), runner verdict PASS, deadline not hit.
Scoring: 05-runs/20261126-122031-pilot_scoring-s0-pilot (Mac CPU, strict EX, frozen extractor). Selection and CU files committed first (7920ada).

| model | n | EX (Wilson 95%) | valid SQL | extract ok | truncated (finish=length) |
|---|---|---|---|---|---|
| Q-7B | 40 | 0.075 (0.026 to 0.199) | 0.750 | 40/40 | 0 |
| Q-14B | 40 | 0.125 (0.055 to 0.261) | 0.775 | 40/40 | 0 |
| G-E4B | 40 | 0.100 (0.040 to 0.231) | 0.625 | 32/40 | 23/40 (57.5%) |
| G-12B | 40 | 0.225 (0.123 to 0.375) | 0.825 | 39/40 | 5/40 (12.5%) |

Q-7B vs Q-14B discordance 0.15 (6 of 40), below the 0.40 margin trigger: no margin update.
G-E4B speed: 16.3 s per question slot, decode 34.5 tok/s, peak VRAM 3.6 GiB; G-12B (5 new questions): 41.4 s per slot, 12.8 tok/s, 8.3 GiB. Selection used the steady G-E4B value 13.79 s per question.

Pilot gates (plan: overflow 0, reasoning 0, extraction >= 95%, truncation < 20%):
- G-E4B FAILS extraction (80%) and truncation (57.5%): 1024 new tokens is not enough for this model with the frozen prompt.
- G-12B: extraction 97.5% passes, truncation 12.5% passes.
- Q-7B, Q-14B pass.
All four EX values have wide intervals; none of the pairwise gaps is established at n = 40.

CU: balance 169.42 before, 168.83 after deletion (about 0.59 CU in about 29 min, about 1.2 CU/h). The reading is not clean under 4.3 (panel end rate not read before deletion), so R = 2.0 and the mechanical spent figure is 192.01 minus 168.83 = 23.18 CU, which is above the 20 CU per experiment cap.

Mechanical selection outcome (03-plan/main-run-selection.json): STOP_REPORT_PILOT_ONLY. No main run is launched. Per plan 3.4/4.6 pilot d is not rerun and nothing in the plan is changed. Hari decides (a) whether the accounting basis (all balance loss since 192.01 charged to this experiment, other projects share the balance) stands, (b) whether to fund a main run or to report pilot only, and (c) how to treat the G-E4B truncation (a plan change, so a Deviation and a new review).
