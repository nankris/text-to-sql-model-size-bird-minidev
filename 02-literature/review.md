# Stage 2: State of the art

Search log: raw/searches.md. Candidates: raw/candidates.csv. Structured table: sources.csv (13 rows).
Not done: Haiku bulk extraction (not available in this batch run); the ml profile read abstracts, the BIRD leaderboard and cards itself.

## Summary of the field
Text-to-SQL accuracy on BIRD and Spider rises with size within a family, but published numbers use different prompts, evidence settings and decoding (greedy vs majority vote), which moves results by several points. In OmniSQL Table 4 (greedy), Qwen2.5-Coder-Instruct goes from 50.9 (7B) to 61.5 (14B) on BIRD dev and from 73.4 to 78.1 on Spider dev (S6): still rising at 14B. On the BIRD leaderboard, small models with scaffolding (sampling 32, execution repair, self judge) reach 71.41 with a 4B generator (S4), so scaffolding competes with size. BIRD Mini-Dev was revised in Oct 2026 with evidence removed in places; its fixed-prompt baselines show frontier models at 84 to 87 on SQLite and a 35B-A3B open model at 21.20 (S3), so the 2026 benchmark is hard for small models. No source found measures Gemma 4 on text-to-SQL, and none measures a Q4_K_M size ladder with VRAM and speed on a T4.

## Per-work notes
See sources.csv for each entry. Key ones: S6 gives the only table with greedy numbers for Qwen2.5-Coder 7B and 14B on Spider and BIRD dev; S3 gives the fixed prompt, the strict EX metric and frontier references; S4 shows scaffolding gains; S7 and S8 give Gemma 4 sizes, LiveCodeBench v6 and memory at Q4_0.

## Standard baselines
Same-family smaller model; strongest cheap alternative of same VRAM class (Gemma 4 E4B vs Qwen 7B; Gemma 4 12B vs Qwen 14B); frontier reference numbers from S3 (not run by us).

## Standard metrics and datasets
Execution accuracy (strict EX from the BIRD Mini-Dev scripts) on BIRD Mini-Dev (S3) and Spider dev with test-suite accuracy (S12); exact match is reported as secondary and is known to under-credit equivalent SQL (S1, S11). Speed in tokens per second and VRAM from nvidia-smi.

## Known pitfalls
1. Prompt format and evidence setting move accuracy by points (S9, S3); hold fixed and use the official prompt.
2. Greedy vs majority vote vs sampling: majority adds 10.4 points for Qwen 7B on BIRD dev (50.9 to 61.3, S6). Report greedy.
3. Floor effect: Qwen3.6-35B-A3B gets 21.20 on Mini-Dev 2026 SQLite (S3); small Q4 models may be near zero, compressing the ladder.
4. Output extraction: the fixed prompt asks for step by step reasoning, then a ```sql block. Extraction bugs and truncation can look like model failure.
5. Contamination: Spider (2018) and BIRD (2023) are public; the 2026 revision only replaces selected instances.
6. Engine and quant confounds: different GGUF uploaders and recipes; Gemma 4 speculative decoding drafts (S8) change speed; thinking mode changes both accuracy and token counts (S7).
7. Spider databases are not on the HF dataset (S12 note), so Spider execution needs a separate download.

## Open questions
- Does accuracy keep rising from 7B to 14B on the revised, harder Mini-Dev, or does it hit a floor?
- Where does Gemma 4 12B and E4B sit relative to Qwen2.5-Coder at matched VRAM?
- How much of the leaderboard's small-model scores is scaffolding that a single greedy pass does not get?

## How our experiment differs
One fixed official prompt, one engine, one quant recipe (Q4_K_M), a size ladder in one family plus two Gemma 4 sizes, single greedy pass with paired bootstrap, VRAM and tokens per second logged alongside accuracy, on the Oct 2026 Mini-Dev revision that no ladder paper has used yet.

## Numbers we expect to reproduce
OmniSQL Table 4 greedy (S6): Qwen2.5-Coder-7B-Instruct BIRD dev 50.9 and 14B 61.5. Our benchmark differs (Mini-Dev 2026, different evidence, Q4_K_M), so the anchor is a direction and rough range, not an equality: the 14B minus 7B gap should be positive. A hard anchor on dataset handling: the strict EX scorer must give 100% on the gold SQL of all 500 questions (the card says 1,500 gold queries executed with 0 errors at current hashes).

## Verdict
RE-ANGLE. The generic question "do bigger models score higher on text-to-SQL" is answered (S6). New angle: the unscaffolded Q4_K_M size ladder on a T4 with VRAM and speed, on the Oct 2026 Mini-Dev revision, including Gemma 4 E4B and 12B, with a pre-registered saturation test (7B to 14B gap) and a floor check.


## Added in revision 1
- Measured on the Mac (src/prompt_stats.py, src/build_d3.py): D1 difficulty is 460 challenging, 32 moderate, 8 simple, so difficulty is not an inference axis on D1; prompts are 2.3k median and 5.2k to 5.8k max tokens; only 13 of 500 question texts match the 2025 archive; evidence is empty for 135 of 500 D1 items (498 of 500 archive items have it).
- Leaderboard row S4 was re-checked live on 2026-11-22: flash-sqlite-4b (Qwen3.5-4B generator + execution repair + self-judge, SC@32) shows New Dev 71.41 and 75.68 for dev and test, and flash-sqlite (2B) 67.49 and 73.73; XiYan-SQL (71.41, Dec 2024) and Databricks RLVR 32B (75.68, Jul 2025) are separate rows with coincident numbers. The reviewer's point R1 is therefore not accepted; the S4 row stays and is flagged as New Dev, not Mini-Dev, and self reported.
- Prior for P1 from S6: the 14B to 32B step is only +3.0 (61.5 to 64.5), which makes saturation a live outcome.
