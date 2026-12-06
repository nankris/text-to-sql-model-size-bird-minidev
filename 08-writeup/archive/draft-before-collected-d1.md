# I ran four small models on 40 text to SQL questions. Gemma E4B ran out of tokens on 23 of them.

Status: unpublished draft. Numbers come from a 40 question pilot on one T4, not from the full benchmark.

I wanted to know whether execution accuracy keeps rising with model size when you run quantized models on a free Colab T4. I have not answered that. What I have is a pilot with 40 questions per model, and the most useful thing in it is a failure: Gemma 4 E4B hit my 1024 new token limit on 23 of 40 answers, 57.5%, and none of those 23 was correct.

## Setup

The questions are a random sample of 40 from the 500 in BIRD Mini Dev (the 2026 SQLite release), drawn once with a fixed seed. Every model saw the same 40, the same prompt (the one the benchmark ships, with the evidence hint in the question and a "think step by step" instruction), greedy decoding, and a cap of 1024 new tokens.

Models, all Q4_K_M GGUF files run in llama.cpp build b12648 on a Colab T4:

- Qwen2.5 Coder 7B Instruct
- Qwen2.5 Coder 14B Instruct
- Gemma 4 E4B (instruction tuned)
- Gemma 4 12B (instruction tuned)

Gemma ran with thinking turned off through the chat template.

Scoring is strict execution accuracy: run the predicted SQL and the gold SQL against the SQLite database and call it correct if the sets of result rows are equal. A prediction that errors, or that has no extractable SQL, scores zero. I scored on my Mac, on CPU, after the GPU runs were done.

One caveat on provenance. The Qwen answers and 35 of the 40 Gemma 12B answers came from an earlier Colab session that a watchdog stopped before it finished. A later session produced the Gemma E4B answers and the remaining 5 Gemma 12B answers. The questions and settings were identical across the two sessions. A second attempt at the 7B model on Kaggle died on a mount path before any model loaded, so it contributes nothing here.

## Results

Execution accuracy, with a 95% Wilson interval, for 40 questions per model:

- Qwen2.5 Coder 7B: 3 correct, 7.5% (2.6% to 19.9%). 30 predictions ran without error, none hit the token cap.
- Qwen2.5 Coder 14B: 5 correct, 12.5% (5.5% to 26.1%). 31 ran, none hit the cap.
- Gemma 4 E4B: 4 correct, 10.0% (4.0% to 23.1%). 25 ran, 23 hit the cap.
- Gemma 4 12B: 9 correct, 22.5% (12.3% to 37.5%). 33 ran, 5 hit the cap.

Every interval overlaps at least one other. With 40 questions, the gap between 3 correct and 9 correct is not something I can call real. The 7B and 14B Qwen models disagreed on 6 questions: the 14B got 4 right that the 7B missed, the 7B got 2 right that the 14B missed, and both got 1. That is the whole evidence for "bigger is better" inside the Qwen pair, and it is six coin flips.

The absolute numbers are low. Part of that is strict scoring with no repair step, and part is that BIRD is hard for models this size with a plain prompt. I did not dig into the error mix beyond counting. In one E4B answer I read, the model wrote column names containing spaces without quoting them, and the query failed to parse.

## The truncation finding

I counted this straight from the raw generation files. Of 40 Gemma E4B answers, 23 ended with finish reason "length", and all 23 used exactly 1024 completion tokens. The longest answer that finished normally used 1000. So the model is not occasionally rambling past the cap. Most of the time it wants more room than I gave it.

What the truncation cost: in 8 of the 23, the answer was cut before any SQL appeared, so there was nothing to run. The other 15 had an SQL block that could be extracted, and none of the 23 was correct. The 17 that finished on their own got 4 right, 23.5% of those 17. I cannot turn that into a corrected E4B score, because I do not know what the 23 would have produced with more room. The 4 of 17 figure is also selected: the questions the model could finish quickly are probably the easier ones.

Gemma 4 12B was cut off on 5 of 40 (12.5%), and again none of those 5 was correct. Neither Qwen model was ever cut off. Their longest answer was 797 tokens.

I had set a rule in advance that truncation above 20% would fail the pilot, so E4B failed it. I did not raise the cap and rerun, because changing a setting after seeing results is exactly how a small pilot turns into a story. Raising the cap is the obvious next step, and it would be a new run with its own label.

## Related work

BIRD introduced the benchmark: 12,751 question and SQL pairs over 95 databases, built to stress dirty values and external knowledge. At the time, the paper reported ChatGPT at 40.08% execution accuracy against 92.96% for humans ([BIRD, arXiv 2305.03111](https://arxiv.org/abs/2305.03111)). The 500 question Mini Dev subset I sampled from is published with fixed prompts ([BIRD Mini Dev on Hugging Face](https://huggingface.co/datasets/birdsql/bird_mini_dev)). Spider is an older cross domain benchmark with 10,181 questions over 200 databases ([Spider, arXiv 1809.08887](https://arxiv.org/abs/1809.08887)).

For models in this size range, OmniSQL fine tuned 7B, 14B and 32B models on 2.5 million synthetic examples and reports matching or surpassing leading closed source and open source models, GPT-4o among them ([OmniSQL, arXiv 2503.02240](https://arxiv.org/abs/2503.02240)). That is a different question from mine: they train for SQL, I run general and code models off the shelf. The Qwen2.5 Coder family comes from the [Qwen2.5 Coder technical report](https://arxiv.org/abs/2409.12186).

I did not find a comparison that runs these exact four quantized models with one prompt on a T4, but I did not search exhaustively, so treat that as "I did not find one."

## What this does not show

- No ranking. Forty questions and one seed give intervals 17 to 25 points wide.
- No scaling claim. Four models from two families, with different training, are not a size ladder.
- No Gemma E4B accuracy. The 10% is a lower bound contaminated by my own token cap.
- Nothing about other quantizations, other prompts, or models with thinking turned on.
- Nothing about repair loops or multiple samples. Published BIRD systems that use them are in a different regime.
- Not one clean session. The answers came from two Colab sessions, and I did not check how much run to run noise greedy decoding has on this setup.

## Reproduce it

The repo is private for now, so there is no link. The ingredients are all public: the Mini Dev release at the revision on the dataset card, the four Hugging Face GGUF repos, llama.cpp build b12648, the shipped prompt, greedy decoding with a 1024 token cap, and a scorer that compares result row sets. A sample of 40 question ids drawn with numpy `default_rng(1).choice(500, 40, replace=False)` and then sorted gives the same questions I used.

## What I will do next

Rerun Gemma E4B with a larger token cap, as its own labelled run, and then decide whether a bigger sample is worth the compute. Until then I would not pick a model from this table.
