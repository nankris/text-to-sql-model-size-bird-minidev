# Stage 1: Question

## Research question
On BIRD Mini-Dev 2026 (SQLite, 500 questions) with one fixed prompt, one inference engine and Q4_K_M weights on a single Colab T4, how does execution accuracy change across Qwen2.5-Coder-Instruct 1.5B, 3B, 7B and 14B and Gemma 4 E4B and 12B, and does it still rise from 7B to 14B?

## Why it matters to AI/ML readers
People choose a local text-to-SQL model by what fits in VRAM. A 16 GB T4 holds up to about 14B at 4-bit. If accuracy keeps rising up to the largest model that fits, buy the biggest quant you can hold; if it saturates earlier, the smaller model is a free speed and memory win.

## Decision-changing result
If 14B beats 7B by 5 points or more (CI excludes 0) on this benchmark, a practitioner with a T4 should run the 14B or Gemma 4 12B and accept the speed cost. If the 7B to 14B gain is under 2 points, they should run the smaller model. If Gemma 4 12B is not better than Qwen2.5-Coder-14B at lower VRAM, the newer general model is not a free upgrade for SQL.

## Scope
- In scope: BIRD Mini-Dev 2026 SQLite (primary, fixed official prompt); optional Spider dev subset for dynamic range; Q4_K_M GGUF in llama.cpp; execution accuracy, exact SQL match, tokens per second, peak VRAM; single greedy pass with paired bootstrap, decode noise check on one model.
- Out of scope: fine-tuning, self-consistency or repair scaffolds, retrieval of schema, MySQL and PostgreSQL dialects, models above 14B dense, quantization levels (that is the separate quantization experiment), frontier API models.

## Origin
Hari's request of 22 Nov 2026 (TickTick task 6b0327678f0887ff0a9755e0). Prompted by cheap models matching frontier coding quality in the news and by the BIRD leaderboard entries where a Qwen3.5 4B generator with execution repair and self judging reaches 71.41 dev (https://bird-bench.github.io/): scaffolding, not size, may be the lever, so we measure the unscaffolded size ladder.
