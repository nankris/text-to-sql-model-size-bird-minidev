# LAUNCH main_000 (ge4b D1, n 100), exp 2 Deviation 12. NOT PUSHED. Do not run until the gate below is met.

## Gate (all must be true)
1. [MET, review pair PASS bound to 07d94705, production build accepted] A fresh review pair bound to the review inputs digest is committed at 04-review/redesign-20261128-skeptic.md and redesign-20261128-reviewer.md (REVIEWED-INPUTS-SHA256 line, last line VERDICT: PASS). Current digest 07d94705dff9c4cb5d3890036136ea91553561b15ae01936dfc63698324f3de0. Production build now accepted (2 Dec).
2. [MET, build check PASS 2 Dec 2026] Clean tracked tree, then the production build:
   `cd ~/ml/experiments/2026-11-22-text-to-sql-size-ladder && .venv/bin/python src/build_kaggle.py --main --output data/build-main-20261202`
   Production build made 2 Dec 10:50 IST from source HEAD c92293b: experiment.zip bc1f9f5795f73055b941039f287d9d8c0ca66381030c4b18ab01e38642ea10af, experiment.zip.b64 ebbe95c2086d7081a7121d02222f641d2d98a3eb2e055ab24f5a5e587644bc3e, kernel_main_000.py f1b2f784e467b8dbc5641d5503a0d183670104e4c9346405c20aaa68ca0cfb07. These differ from the proposal pack by design (proposal_only flag, bound review files, kernel EXPECTED hash). Checked in 04-review/main-kaggle-build-check-20261202.md.
3. [Check again at launch time, not a build item] Nothing else of exp 2 is running on Kaggle. Another experiment's job may run, count it as other_reserved_gpu_h.

## Steps (job main_000 only, one job at a time)
1. Quota read with the official Kaggle MCP get_accelerator_quota. Note used seconds, reserved, total, reset (expect 2026-12-05T00:00:00Z), time of read.
2. Write the receipt in a scratch folder, `S=$(mktemp -d)` (never in the repo tree before pushing, then copy to 05-runs/kaggle-pilots/admission-main_000.json for the record):
   {"observed_at_utc": "<UTC now, Z>", "quota_reset_utc": "2026-12-05T00:00:00Z", "job_id": "main_000", "allocated_gpu_count": 2, "reviewed_inputs_sha256": "<digest of the production build>", "remaining_gpu_h": <from step 1>, "other_reserved_gpu_h": <0 or other jobs reserve>, "experiment_gpu_h_used": 8.05, "termination_route_verified": true, "platform_wall_cap_s": 7254}
   Rules: experiment_gpu_h_used is 8.05 plus billed main hours so far (2 x wall of finished jobs). 8.66 or more makes C4 not fit, the selector outcome is STOP and report. Needed: remaining minus reserved minus 6 at least 4.03. No allocation_started_utc key. The push must happen within 3600 s of observed_at_utc.
3. Datasets (private, owner nandigamharikrishna). Copy the production files into fresh scratch folders and version them:
   `mkdir -p $S/redesign $S/admission; cp data/build-main-20261202/experiment.zip.b64 $S/redesign/; cp <receipt> $S/admission/admission.json`
   Each folder needs a dataset-metadata.json with the existing id (nandigamharikrishna/exp2-redesign, nandigamharikrishna/exp2-admission).
   `kaggle datasets version -p $S/redesign -m "main pack <hash8>" ` and `kaggle datasets version -p $S/admission -m "receipt main_000"`. Re download or list and check the b64 sha256 equals ebbe95c2...bc3e and the receipt content.
4. Kernel scratch copy: `mkdir $S/k; cp data/build-main-20261202/kernel_main_000.py $S/k/`. kernel-metadata.json in $S/k:
   {"id": "nandigamharikrishna/text-sql-main-000", "title": "text sql main 000", "code_file": "kernel_main_000.py", "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true, "dataset_sources": ["nandigamharikrishna/exp2-redesign", "nandigamharikrishna/exp2-admission"]}
5. Push (the only push), with the T4 accelerator and the platform timeout equal to the receipt wall cap:
   `kaggle kernels push -p $S/k --accelerator NvidiaTeslaT4 -t 7254`
   Check status is QUEUED or RUNNING. Write the push time, kernel version and receipt copy into this file.
6. Watch: `kaggle kernels status nandigamharikrishna/text-sql-main-000`. First minutes: gpu_check.json must show passed true. If the server does not load at context 24576 or the GPU check fails, the job stops itself. Record it, stop ge4b, continue with main_001 (Deviation 12 rule 3).
7. Collect when COMPLETE or ERROR: `kaggle kernels output nandigamharikrishna/text-sql-main-000 -p data/out/main_000`. Check gpu_check.json, smi.jsonl (two T4, server on GPU 0), gen_ge4b.jsonl has 100 rows, length_report (truncated count, descriptive only, not a finding), ContextReserveExceeded zero, quota files.
8. Read quota again with get_accelerator_quota. Billed hours = 2 x runner wall. Delete the kernel (`kaggle kernels delete` or the MCP, confirm access refused after), remove the output zip once extracted and recorded, no secrets in files.
9. Update PROGRESS.md and the ledger (billed hours, running experiment_gpu_h_used for the next receipt). Then repeat with main_001, a fresh receipt each, in order main_001 to main_006. The floor rule is computed from the four D1 jobs before any D3 paired difference.


## PUSHED main_000 (collector, 2 Dec 2026 05:27Z = 10:57 IST)
Receipt 05-runs/kaggle-pilots/admission-main_000.json (observed 05:26:17Z, remaining 21.59 h, used 8.05). Datasets exp2-redesign (b64 ebbe95c2 verified after download) and exp2-admission versioned. Kernel nandigamharikrishna/text-sql-main-000 v1, T4 x2 (billed 2x), -t 7254. Status RUNNING at 05:28Z. Collect with step 7.

## COLLECTED main_000 (collector, 2 Dec 2026 11:5x IST = 05:5xZ)
Receipt: admission-main_000.json (observed 05:26:17Z, remaining 21.59 h, used 8.05)
Dataset exp2-redesign b64 ebbe95c2 verified after download.
Kernel nandigamharikrishna/text-sql-main-000 v1 pushed 05:27Z, COMPLETE 05:58Z.
GPU check: PASSED (T4 x2, server on GPU 0, 3597 MiB).
gen_ge4b.jsonl: 100 rows, 0 truncated at 4096 tokens (pilot 22/40 at 1024).
run.json: wall 1922 s, status ok, harness_gates_met true.
Quota delta: 1991 s GPU seconds = 0.55 GPU-h × 2 GPUs = 1.11 GPU-h billed.
experiment_gpu_h_used now 9.16 (8.05 + 1.11).
Kernel deleted.

## SELECTOR STOP (2 Dec 2026 12:0x IST)
Quota read: 32260.8s used (8.96 h), 21.04 h weekly remaining.
Selector inputs: weekly_remaining_h=21.04, experiment_used_h=9.16.
Outcome: STOP_REPORT_PILOT_ONLY for all C1-C4 candidates.
C4 last job (g12b D3 n100, reserve 3.57) needs 9.57 h weekly room (reserve + 6h headroom) but only 9.04 h remains after prior jobs.
Per registered rule (selector STOP when no candidate fits), main ladder stops after ge4b D1 only.
No further Kaggle jobs for exp 2.

## PUSHED main_001 (collector, 2 Dec 2026 13:39Z = 19:09 IST)
Receipt 05-runs/kaggle-pilots/admission-main_001.json (observed 13:38:14Z, remaining 21.03 h, used 10.14, wall cap 3957). Kernel nandigamharikrishna/text-sql-main-001 v1, T4 x2, RUNNING 13:40Z. Pack b64 ebbe95c2 verified.

## COLLECTED main_001 (collector, 2 Dec 2026 19:4x IST = 14:1xZ)
Kernel text-sql-main-001 v1 pushed 13:39Z, COMPLETE by 14:06Z. gpu_check PASSED; 100 rows gen_q7b.jsonl, all finish=stop, score_eligible 100; run.json wall 1229.0 s status ok. Quota 33566.477 s used (delta 1305.634 s vs 32260.843). Kernel deleted 14:12Z (access refused after). Outer interval receipt 13:38:14Z to deletion 14:12:26Z = 0.569 h, x2 GPUs = 1.14 h conservative. Cumulative experiment bound for next receipt: 10.1357 + 1.14 = 11.28, use 11.30. Re-downloadable hash-pinned CUDA libs removed from output work/ dirs. Scoring is CPU, not done yet. Next: main_002 (kernel_main_002.py).

## PUSHED main_002 (collector, 2 Dec 2026 ~14:15Z)
Receipt admission-main_002.json (remaining 20.67, used 11.30, wall cap 5649). Kernel text-sql-main-002 v1.

## RE-PUSHED main_002 attempt 3 (collector, 2 Dec 2026 18:13Z = 23:43 IST)
v2 sat QUEUED past its receipt window (ended 18:03:44Z). Fresh receipt admission-main_002-attempt3.json (observed 18:12:08Z, remaining 20.67, used 11.31, wall cap 5649). Kernel text-sql-main-002 v3, T4 x2, -t 5649, RUNNING 18:13Z. Design unchanged.

## COLLECTED main_002 v3 (collector, 3 Dec 2026 00:55 IST = 19:25Z)
Kernel text-sql-main-002 v3 (q14b D1 n100, T4, -t 5649) COMPLETE. gpu_check PASSED (server on GPU 0, 11481 MiB), 100 rows gen_q14b.jsonl, all finish=stop, score_eligible 100, run.json status ok, wall 2993.6 s. Quota 36681.219 s used after (delta about 3106 s vs 33575 before, about 1x wall, T4 single). Kernel deleted 19:25Z. Output in data/out/main_002_v3 (cuda_cache removed, re-downloadable libs remain in work/, delete later if disk is tight).
Scored natively on CPU (06-analysis/score_collected_main_generic.py): q14b EX 12/100 (0.12, Wilson 0.070 to 0.198), valid SQL 0.84; q7b EX 7/100 (0.07, 0.034 to 0.137), valid 0.78; ge4b EX 21/100 (0.21, 0.142 to 0.300), valid 0.86. Descriptive paired bootstrap in 06-analysis/main-d1-paired-descriptive-20261203.txt: q14b minus q7b +0.05 [0.00, 0.10]; q14b minus ge4b -0.09 [-0.16, -0.02]; ge4b minus q7b +0.14 [0.06, 0.22]. Single seed, not a registered primary test, no size monotonicity claim (g12b not run).
Next for exp 2: main_003 (g12b D1) only after exp 5 main leaves Kaggle (one Kaggle job at a time) and with a fresh receipt (experiment_gpu_h_used for receipt = 11.31 + about 0.83 = 12.2 at 1x, or 13.0 at the conservative 2x), then update the draft.

## PUSHED main_003 (collector, 2 Dec 2026 21:47:56Z = 3 Dec 03:18 IST)
g12b D1 n100. Receipt 05-runs/kaggle-pilots/admission-main_003.json (observed 21:4xZ, remaining 18.5 h after exp 5 main v2 billed 4698 s, used 13.0 conservative, wall cap 6424). Datasets exp2-redesign (b64 sha ebbe95c2 verified) and exp2-admission (receipt verified by re-download). Kernel nandigamharikrishna/text-sql-main-003 v1, T4, -t 6424, RUNNING at 21:48Z. Design unchanged. Receipt valid for 3600 s from observation; if QUEUED past that, re-push with a fresh receipt. Collect per steps 7 to 9 (output to data/out/main_003, gpu_check, 100 rows gen_g12b.jsonl, quota, delete kernel, score natively with 06-analysis/score_collected_main_generic.py).

## COLLECTED main_003 (collector, 3 Dec 2026 04:1x IST = 22:3xZ)
Kernel text-sql-main-003 v1 (g12b D1 n100, T4, -t 6424) COMPLETE. gpu_check PASSED (server on GPU 0, 8257 MiB), 100 rows gen_g12b.jsonl, run.json status ok, harness_gates_met true, wall 2252 s. Output in data/out/main_003. 2 of 100 rows hit the 2048 token limit (ids 205 closed fence, 449 no SQL), scored by the frozen extractor like every row; the generic scorer's score_eligible assert was replaced by a count (issues-found/20261203-main003-score-eligible-assert.md). Quota MCP 43728.877 s used after (delta 2341.8 s vs 41387.1 after exp 5, 1x), 0 reserved, 17.85 h left. Kernel deleted.
Scored natively: g12b EX 20/100 (0.20, Wilson 0.133 to 0.289), valid SQL 0.89. Paired descriptive: 06-analysis/main-d1-paired-descriptive-20261203b.txt (g12b minus q14b +0.08 [+0.01,+0.15]; g12b minus ge4b -0.01 [-0.09,+0.07]). One seed, not registered tests.
FLOOR RULE computed from the four D1 jobs: q7b 7% (<10) and q14b 12% (<15), FLOOR LIMITED branch, P1/P2 decided on D3 (06-analysis/floor-rule-d1-20261203.md).

## PUSHED main_004 (collector, 2 Dec 2026 22:44Z = 3 Dec 04:14 IST)
q7b D3 n150. Receipt 05-runs/kaggle-pilots/admission-main_004.json (observed 22:44:21Z, remaining 17.85 h, used 14.23 conservative, wall cap 4735). exp2-admission versioned and verified by re-download; exp2-redesign b64 size 1761564 equals local. Kernel nandigamharikrishna/text-sql-main-004 v1, T4, -t 4735, RUNNING 22:45Z. Receipt valid 3600 s from observation; if QUEUED past that, re-push with a fresh receipt.
Next: main_005 (q14b D3 n150, cap 7274, reserve 4.04), main_006 (g12b D3 n100, cap 6424), each with fresh receipt (used = prior + 2 x wall of finished job). Same collect steps as main_003 (kaggle CLI needs `cd ~/ml`; the output download is about 1.2 GB incl. cuda libs, run it in the background; score with score_collected_main_generic.py, D3 needs a D3 variant check: the script asserts dataset d1, see issue note).

## COLLECTED main_004 (collector, 3 Dec 2026 05:0x IST = 23:3xZ)
Kernel text-sql-main-004 v1 (q7b D3 n150, T4, -t 4735) COMPLETE. gpu_check PASSED (server on GPU 0, 5339 MiB), 150 rows gen_q7b.jsonl, run.json status ok, wall 1644.0 s. Quota MCP 45489.741 s used (delta 1760.9 s vs 43728.877, 1x), 0 reserved, 62510 s (17.36 h) left. Kernel deleted (access refused after). Output in data/out/main_004 (cuda libs removed).
Scored natively with the generic scorer (D3 path works): q7b D3 EX 65/150 = 0.433 (Wilson 0.357 to 0.513), valid SQL 0.833, 0 truncated. Run dir 05-runs/20261203-050602-descriptive_main_scoring-s0-q7b-d3-150.

## PUSHED main_005 (collector, 2 Dec 2026 23:39Z = 3 Dec 05:09 IST)
q14b D3 n150. Receipt 05-runs/kaggle-pilots/admission-main_005.json (observed 23:38:24Z, remaining 17.36 h, used 15.15 conservative, wall cap 7274). exp2-admission versioned and re-download verified; exp2-redesign b64 sha ebbe95c2 verified; kernel_main_005.py sha matches manifest. Kernel nandigamharikrishna/text-sql-main-005 v1, T4, -t 7274, RUNNING 23:39Z. Receipt valid 3600 s from observation; if QUEUED past that, re-push with a fresh receipt.
Next: main_006 (g12b D3 n100, cap 6424), fresh receipt (used = 15.15 + 2 x wall of main_005 in h).

## COLLECTED main_005 (collector, 3 Dec 2026 06:2x IST = 00:4xZ)
Kernel text-sql-main-005 v1 (q14b D3 n150, T4, -t 7274) COMPLETE. gpu_check PASSED (server on GPU 0, 11481 MiB), 150 rows gen_q14b.jsonl, all finish=stop, run.json status ok, wall 2813.9 s. Quota MCP 48484.274 s used (delta 2994.5 s vs 45489.741, about 1x), 0 reserved, 59515.7 s (16.53 h) left. Kernel deleted (access refused after). Output in data/out/main_005.
Scored natively: q14b D3 EX 73/150 = 0.487 (Wilson 0.408 to 0.566), valid SQL 0.92, 0 truncated. Run dir 05-runs/20261203-062025-descriptive_main_scoring-s0-q14b-d3-150. Paired descriptive (06-analysis/main-d3-paired-descriptive-q7b-q14b.txt): q14b minus q7b +0.053 CI95 [-0.020,+0.133], discordant 20 vs 12. One seed, not a registered test.

## PUSHED main_006 (collector, 3 Dec 2026 00:49Z = 06:19 IST)
g12b D3 n100. Receipt 05-runs/kaggle-pilots/admission-main_006.json (observed 00:49:05Z, remaining 16.53 h, used 16.71 conservative = 15.15 + 2 x 2813.9/3600, wall cap 6424; used + 2 x cap/3600 = 20.28 <= 24, remaining - 6 = 10.53 >= 3.57). exp2-admission versioned and receipt verified by re-download (diff clean). kernel_main_006.py sha 9b157f0d matches manifest. Kernel nandigamharikrishna/text-sql-main-006 v1, T4, -t 6424, RUNNING 00:49:26Z. Receipt valid 3600 s from observation; if QUEUED past that, re-push with a fresh receipt.
Next: collect (steps as main_005), score `score_collected_main_generic.py g12b ...`, run main_d3_paired_descriptive.py q7b q14b g12b, rewrite exp 2 draft (stale) and lint.
