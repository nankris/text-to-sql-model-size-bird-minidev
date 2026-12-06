# Does a bigger model write better SQL? A small test that mostly says "not sure"

I ran four quantized open models on BIRD Mini Dev text to SQL questions, on a free Kaggle T4. On the question set that was meant to decide, Qwen2.5 Coder 14B scored 5.3 points higher than Qwen2.5 Coder 7B. My preregistered test calls that inconclusive: the 97.5% interval runs from minus 3.6 to plus 14.0. The Gemma 4 12B against Qwen 14B comparison is inconclusive too. I used one seed and one prompt, and I had to cut the design down along the way, which is listed below. Treat this as a small descriptive test. It does not settle which size to pick.

## What I ran

Models, all Q4_K_M quantized and served with a pinned llama.cpp CUDA build with greedy decoding: Qwen2.5 Coder 7B, Qwen2.5 Coder 14B, Gemma 4 E4B and Gemma 4 12B. Each server was checked to hold GPU memory before any question went in, because an earlier Kaggle attempt had silently fallen back to CPU and produced nothing usable.

The metric is strict execution accuracy. Run the predicted query and the reference query on the same SQLite database, then compare the sets of result rows. A query that runs can still answer the wrong question. I scored the saved replies on a Mac CPU.

Two question sets, kept separate:

- D1: 100 questions from the 2026 Mini Dev update, run for all four models. 92 of them are rated challenging, 7 moderate and 1 simple.
- D3: questions from the older July 2025 Mini Dev archive, which is easier. The registered list has 200 questions (59 simple, 100 moderate, 41 challenging). The Qwen jobs ran 150 of them (46 simple, 74 moderate, 30 challenging) and Gemma 4 12B ran 100 (31 simple, 51 moderate, 18 challenging).

## What changed from the plan

I registered a plan before running anything. The plan did not survive contact with the free quota, and you should know how.

- D1 has 100 questions, not the registered 500. That is below even the smallest fallback size in my registered cut rule. I approved it as the owner of the experiment, so this is a deliberate override, not something the rule allowed.
- D3 has 150, 150 and 100 questions, not the registered 200. The cut order was fixed before any run, to fit the weekly Kaggle quota. It was not a late shortfall in the last job.
- The registered ladder also had Qwen 3B and Qwen 1.5B. I dropped both. The planned run to run noise block and the ablations were not run either.
- The output cap was registered at 1024 tokens. It ran at 2048 for the Qwen models and Gemma 4 12B, and at 4096 for Gemma 4 E4B, because 22 of its 40 pilot replies were cut off at 1024. Gemma 4 E4B therefore had twice the output budget of the models it is compared with.
- The registered platform was Colab. The earlier pilots ran there, and after I did the accounting they used 27.01 compute units against a cap of 20 that I had set. That figure counts two unattributed balance drops on a shared account, which I charged to this experiment. The main runs moved to Kaggle for that reason.

## D1: everything is near the floor

| Model | Correct of 100 | 95% Wilson interval | Valid SQL |
|---|---|---|---|
| Qwen2.5 Coder 7B | 7 | 3.4 to 13.7 | 78 |
| Qwen2.5 Coder 14B | 12 | 7.0 to 19.8 | 84 |
| Gemma 4 E4B | 21 | 14.2 to 30.0 | 86 |
| Gemma 4 12B | 20 | 13.3 to 28.9 | 89 |

The preregistered rule said: if the 7B model scores under 10% and the 14B model under 15%, treat D1 as floor limited and decide the size questions on D3. Both conditions held, so D1 is reported beside the registered comparisons and D3 decides. For Gemma 4 12B, 2 of 100 replies hit the 2048 token limit; I scored them as the extractor returned them.

## D3: where a comparison is possible

| Model | n | Correct | Execution accuracy | 95% Wilson interval | Valid SQL |
|---|---|---|---|---|---|
| Qwen2.5 Coder 7B | 150 | 65 | 43.3% | 35.7 to 51.3 | 83.3% |
| Qwen2.5 Coder 14B | 150 | 73 | 48.7% | 40.8 to 56.6 | 92.0% |
| Gemma 4 12B | 100 | 57 | 57.0% | 47.2 to 66.3 | 97.0% |

## The registered comparisons

The registered method: paired differences on shared questions, 10000 resamples, and the wider of a question level bootstrap and a database level bootstrap decides. The two primary comparisons use 97.5% intervals. The outcome is BETTER if the lower bound is above zero and the gap is at least 5 points, EQUIVALENT if the whole interval sits inside plus or minus 6 points, WORSE in the mirror case, and INCONCLUSIVE otherwise. I did not change these thresholds.

| Comparison | Set | n | Difference | Interval (wider of the two) | Only first right / only second right | Outcome |
|---|---|---|---|---|---|---|
| Qwen 14B minus Qwen 7B (P1) | D3 | 150 | +5.3 | 97.5%: -3.6 to +14.0 | 20 / 12 | INCONCLUSIVE |
| Gemma 4 12B minus Qwen 14B (P2) | D3 | 100 | +7.0 | 97.5%: -3.0 to +17.0 | 14 / 7 | INCONCLUSIVE |
| Qwen 14B minus Qwen 7B (P1) | D1, beside | 100 | +5.0 | 97.5%: -1.0 to +11.0 | 6 / 1 | INCONCLUSIVE |
| Gemma 4 12B minus Qwen 14B (P2) | D1, beside | 100 | +8.0 | 97.5%: +0.0 to +16.0 | 11 / 3 | INCONCLUSIVE |
| Gemma 4 12B minus Qwen 7B (secondary) | D3 | 100 | +6.0 | 95%: -4.7 to +17.0 | 14 / 8 | INCONCLUSIVE |

Both primaries are inconclusive on D3, and on D1 as well. Inconclusive means this design cannot resolve the question at this n. It does not mean there is no difference. With these sample sizes the design could not have reached EQUIVALENT either, so "no difference" was never a possible answer.

One more thing the table hides. The Gemma 4 12B job ran 100 D3 questions and the Qwen jobs ran 150, so the model rows above are not on the same questions. On the 100 questions all three models ran, Qwen 7B got 51, Qwen 14B got 50 and Gemma 4 12B got 57. The Qwen ordering reverses on shared questions. The whole 5.3 point Qwen gap comes from the other 50 questions, where Qwen 14B got 23 and Qwen 7B got 14. I make no claim that accuracy rises with size. The share of valid SQL does rise on the shared questions: 85, 91 and 97 of 100.

## What this does and does not say

On D1, Gemma 4 E4B and Gemma 4 12B both scored above Qwen2.5 Coder 7B, by 14.0 points (95% interval plus 6.0 to plus 22.0) and 13.0 points (plus 6.0 to plus 20.0). D1 is floor limited, though, and E4B had the larger output cap described above. Gemma 4 12B minus Gemma 4 E4B is minus 1.0 with a 95% interval from minus 9.0 to plus 7.0, wider than the plus or minus 6 margin, so the registered reading is inconclusive and I cannot say they matched. "Smaller" for E4B means effective parameters only: its file is 4.98 GB against 4.68 GB for Qwen 7B. This test cannot say why the models ordered the way they did.

The caveats, plainly:

- One generation seed. The intervals resample questions. They say nothing about run to run variation.
- One prompt recipe and quantized weights only. There is no unquantized baseline. The Qwen files come from the official Qwen repositories and the Gemma files from unsloth, so the quantization recipes may differ.
- Qwen2.5 Coder is a 2024 family and Gemma 4 is a 2026 family, so vintage and vendor are mixed up with size. Gemma ran greedy with thinking off, not at its recommended temperature.
- Contamination. BIRD is public, and these models may have seen its dev questions. Larger models memorise more, which would push a 14B over 7B gap upward. D3 comes from the older archive, which has been public longer than the 2026 update, so the risk is larger on the set that decides. I ran no probe for it.
- D1 and D3 are different question samples with different difficulty mixes. Qwen 7B went from 7% to 43% between them, and that is mostly D1 being 92 challenging questions out of 100 while D3 is much easier. Numbers do not carry across.
- The Gemma 4 12B job ran on 100 D3 questions, the Qwen jobs on 150. Paired comparisons use the shared questions only.

## Related work

Spider ([Yu et al.](https://arxiv.org/abs/1809.08887)) and [BIRD](https://arxiv.org/abs/2305.03111) are the benchmarks behind most text to SQL numbers. [DAIL SQL](https://arxiv.org/abs/2308.15363) showed how much prompt design moves results, and [CodeS](https://arxiv.org/abs/2402.16347) built open models specialised for the task. The Qwen models come from the [Qwen2.5 Coder report](https://arxiv.org/abs/2409.12186), and the Gemma 4 sizes are described in the [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4).

The closest published anchor is [OmniSQL](https://arxiv.org/abs/2503.02240), Table 4. It evaluates the same two Qwen models, unquantized, with greedy decoding on BIRD dev: 50.9 for 7B and 61.5 for 14B, a gap of 10.6 points. That used a different prompt and a different dataset version than mine. My D3 gap is 5.3 points with an interval that includes both zero and 10.6, so my data neither confirm nor contradict the published gap. The OmniSQL numbers are not a matched baseline and I did not mix them into any table above.

## Reproduce it

The code, scorer, prompts, saved replies and raw scored rows live in a private repository for now. I will link it here once it is public, so today you cannot run these commands from this post alone. With the repository in hand, the scoring and the statistics run on a CPU:

```bash
uv sync
uv run python 06-analysis/score_collected_main_generic.py q7b <directory with the saved replies>
python3 -I 06-analysis/export_final_claims.py
```

The last command recomputes every count, Wilson interval and registered comparison above from the scored rows and writes `06-analysis/claims.json`. A separate check script confirms that each number in this post appears there or in a cited source. The benchmark is [BIRD Mini Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev), pinned to a fixed revision in the repository. The inference engine is [llama.cpp](https://github.com/ggml-org/llama.cpp) release b12648.

## How the free GPU budget shaped this

An earlier Kaggle pilot was thrown out for the CPU fallback, and a later rerun was held while I reconciled GPU quota accounting. After that, each job needed a fresh quota receipt before launch. I would not choose a production SQL model from this. If you want an answer, the next step is several seeds and a larger D3.

## Sources

- Yu et al., Spider: https://arxiv.org/abs/1809.08887
- BIRD benchmark: https://arxiv.org/abs/2305.03111
- BIRD Mini Dev dataset card: https://huggingface.co/datasets/birdsql/bird_mini_dev
- DAIL SQL: https://arxiv.org/abs/2308.15363
- CodeS: https://arxiv.org/abs/2402.16347
- Qwen2.5 Coder technical report: https://arxiv.org/abs/2409.12186
- OmniSQL: https://arxiv.org/abs/2503.02240
- Gemma 4 model card: https://ai.google.dev/gemma/docs/core/model_card_4
- llama.cpp: https://github.com/ggml-org/llama.cpp
