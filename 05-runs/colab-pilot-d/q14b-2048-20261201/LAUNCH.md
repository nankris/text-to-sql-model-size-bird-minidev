# q14b only fresh 2048 token pilot, Colab T4, 1 Dec 2026 (PREPARED, NOT LAUNCHED)

Status: prepared on CPU. No Colab call was made. It must not run until the Deviation 11 review accepts it and Hari approves the launch. A pilot of 40 questions is a harness and gate check, not a result.

Why: Deviation 5 requires a fresh 2048 token pilot per model. q14b has only pilot c at 1024 tokens (0 of 40 truncated). This pilot measures q14b at the registered 2048 cap with the same route as the 1 Dec ge4b and g12b rerun.

## What it is
- Route: the detached Colab CLI route of `05-runs/colab-pilot-d` (colab new, upload, nohup exec, poll, download, stop). Never blocking `colab run` from cron.
- Script: `script_embedded.py` in this folder, derived from `../script_embedded.py` (sha256 65968ecfaad5ec1548ff373e88f73e3ee18e4321be2c03ba05175aaec772fb2b) by `derive_script.py`. Derived sha256 240c36a6b68c454b47f57aebd65d5cd7bd11f4d585cfe93919b3f5922f1431f9 (schedule revision of 2 Dec 2026 plus the GPU execution check; the earlier a52d718c... is superseded). Same runner, same prompt, same 40 ids, same b12648 asset hashes, same model pin, greedy.
- Differences, all listed: active_models ["q14b"]; resume empty (no pilot c rows reused, 40 fresh); label colab-pilot-q14b-2048; max_tokens 1024 to 2048; script_deadline_s 2100, runtime_wall_cap_s 2400 (was 1740 and 1800; collector decision of 2 Dec 2026 for Blocker 2); cu_cap_pilot_d 1.0 (unchanged); q14b windows download 120 s, load 90 s, gen 1110 s (setup 180 s), so the schedule sums to 1500 s, the soft deadline is 1860 s (2100 minus request_timeout_s 240) and the slack is 360 s. The budget_schedule header field is rebuilt for q14b only. GPU execution check added (see below).
- Expected cost: at most 2400 s of session, about 0.83 CU at 1.24 CU/h worst case, expected about 0.6 CU if the script finishes near 1600 s. CU cap 1.0 stays. Pilot c measured q14b generation at 1056 s, load 42 s.
- Header: builder_sha256 0b4d3a33... is the current `src/build_colab_v3.py` (unchanged). script_sha256 is computed at run time and cell_chars is null for a derived file, neither is a launch risk. Also the runner has no ContextReserveExceeded check; `post_check.py` does it on the Mac after download (prompt tokens plus 2048 must not exceed 8192).
- GPU execution check (new, port of the exp 2 Kaggle check, `gpu_check_script.diff` is exactly this change): after the server is healthy and before the first request, nvidia-smi memory.used must read above 0 MiB (polls up to 5 s). Zero or unreadable drops the model, no request is made, the run ends with pilot_verdict FAIL, and the readings are in run.json under models.q14b.gpu_check. Caveat: the reading is device wide, so it includes the parent process CUDA context recorded as gpu_mem_baseline_mib; compare vram_after_load_mib and gpu_check.memory_used_mib with the baseline when inspecting.
- Gates read after collection (unchanged): extraction at least 95 percent, truncation below 20 percent, zero reasoning tokens, zero context overflow, T4 execution check. Score with `src/pilot_score.py` on the Mac. If the 2400 s cap is missed, report pilot incomplete; no rerun without approval.

## Allocation rate check (abort rule)
Run `colab usage` right after allocation. If the rate shown is above 1.5 CU/h (T4 expected 1.24), run `colab stop -s exp2-q14b-2048` at once and report. Record balance before and after.

## Exact commands (run from this folder, one Colab job at a time)
```
cd ~/ml/experiments/2026-11-22-text-to-sql-size-ladder/05-runs/colab-pilot-d/q14b-2048-20261201
colab usage                                     # balance before, no other active sessions
colab new --gpu T4 -s exp2-q14b-2048
colab usage                                     # rate check, abort if above 1.5 CU/h
colab upload script_embedded.py /content/script_embedded.py -s exp2-q14b-2048
colab exec -s exp2-q14b-2048 -f exec_launch.py --timeout 45 > launch.out 2>&1
# poll about every 5 minutes, never blocking
colab exec -s exp2-q14b-2048 -f exec_poll.py --timeout 45 > poll.out 2>&1; tail -c 1200 poll.out
# when poll shows a COLLECT_READY path (or at 2400 s from allocation, whichever is first)
colab download /content/pilot_d_out.zip pilot_q14b_2048_out.zip -s exp2-q14b-2048
colab stop -s exp2-q14b-2048
colab usage                                     # balance after, confirm 0 active sessions
colab sessions
```
After download, on the Mac: unzip into a new empty directory, run `python3 -I post_check.py <dir>/gen_q14b.jsonl`, then score with `src/pilot_score.py`. Record balance before and after in `05-runs/colab-cu-ledger-20261201.md`.

Wall timer: the operator stops the session at 2400 s from `colab new` even if the poll shows no COLLECT_READY.
