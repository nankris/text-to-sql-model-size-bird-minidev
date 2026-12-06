# Text to SQL on a free T4: a 40 question pilot, and a model that ran out of tokens

Small pilot, n = 40 questions per model, one run each. Gemma 4 E4B hit my 1024 token cap on 23 of its 40 answers.

I wanted to know whether text to SQL accuracy keeps rising with model size when you run quantized models on a free Colab T4. I did not get an answer. What I got is a pilot of 40 questions per model, and the most useful thing in it is a failure of my own setup: Gemma 4 E4B was cut off at 1024 new tokens on 23 of 40 answers (57.5%), and none of those 23 was correct. The four accuracy numbers below are small and noisy, and the larger size ladder I planned has not run, so I have nothing to say about it.

![How the pilot was set up: 500 BIRD Mini Dev questions, a sample of 40, one prompt with greedy decoding and a 1024 token cap, four quantized models on a Colab T4, SQL run and scored on a Mac CPU](images/setup_diagram.png)

## Setup

The questions are a random sample of 40 from the 500 in BIRD Mini Dev (the 2026 SQLite release), drawn once with a fixed seed. Every model saw the same 40, the same prompt (the one the benchmark ships, with the evidence hint in the question and a "think step by step" instruction), greedy decoding, and a cap of 1024 new tokens.

The models are four instruction tuned checkpoints, all Q4_K_M GGUF files run in llama.cpp build b12648 on a Colab T4: Qwen2.5 Coder 7B, Qwen2.5 Coder 14B, Gemma 4 E4B and Gemma 4 12B. Gemma ran with thinking turned off through the chat template. The reasoning field came back empty on all 40 E4B answers.

Scoring is strict execution accuracy. I run the predicted SQL and the gold SQL against the SQLite database and call the answer correct if the sets of result rows are equal. A prediction that errors, or that has no extractable SQL, scores zero. I scored on my Mac, on CPU, after the GPU runs were done.

This sample is hard. Of the 500 questions, 460 are labeled challenging, and 37 of my 40 are challenging, 3 moderate.

Where the answers came from matters. The Qwen answers and 35 of the 40 Gemma 12B answers came from an earlier Colab session that was stopped by a hard deadline before it finished. A later session produced the Gemma E4B answers and the other 5 Gemma 12B answers. Questions and settings were identical across the two sessions.

One more failed run, kept short: a Kaggle rerun of the Qwen 7B model with a 2048 token cap produced only timeouts, and the GPU telemetry showed 0 MiB in use on both T4s in all 3938 samples, which fits a server running on CPU. I have not proved why. It produced no usable answers, so it is not in any number here.

## Results

![Execution accuracy per model on 40 questions: Qwen2.5 Coder 7B 3 correct, 14B 5 correct, Gemma 4 E4B 4 correct with 23 answers at the cap, Gemma 4 12B 9 correct with 5 at the cap](images/results_table.png)

Every interval overlaps at least one other. With 40 questions, the gap between 3 correct and 9 correct is not something I can call real. The two Qwen models disagreed on 6 questions: the 14B got 4 right that the 7B missed, the 7B got 2 right that the 14B missed, and both got 1. That is all the evidence I have for "bigger is better" inside the Qwen pair, and it is six questions.

The absolute numbers are low. Part of that is strict scoring with no repair step, part is a hard sample, and part is a plain prompt on small quantized models. I did not dig into the error mix beyond counting. In one E4B answer I read, the model wrote column names with spaces in them without quoting, and the query errored.

For scale, a published comparison on BIRD dev (OmniSQL, greedy decoding) lists Qwen2.5 Coder Instruct at 50.9 for 7B and 61.5 for 14B. Different benchmark release and a different prompt, so those are not numbers to compare against mine. I only note that my 7.5% and 12.5% sit far below them, and I did not test why.

## The truncation finding

I counted this from the raw generation files. Of 40 Gemma E4B answers, 23 ended with finish reason "length", and all 23 used exactly 1024 completion tokens. The longest answer that finished normally used 1000. The mean E4B answer used 886.9 tokens, against 461.4 for Qwen 7B and 468.0 for Qwen 14B.

The model is not occasionally rambling past the cap. Most of the time it wants more room than I gave it. It writes a long plan in the reply before the SQL block, which the prompt asks for, and the plan eats the budget.

![Where the 40 Gemma 4 E4B answers went: 23 stopped at the 1024 token cap, of which 8 had no SQL and 15 had SQL that could be run, none correct; 17 finished on their own with 4 correct](images/truncation_breakdown.png)

In 8 of the 23 the answer was cut before any SQL appeared, so there was nothing to run. The other 15 had a SQL block I could extract, and none of the 23 was correct. The 17 that finished on their own got 4 right, 23.5% of those 17. I cannot turn that into a corrected E4B score, because I do not know what the 23 would have produced with more room. The 4 of 17 figure is also selected: the questions the model could finish quickly are probably the easier ones.

Gemma 4 12B was cut off on 5 of 40 (12.5%), and none of those 5 was correct. Neither Qwen model was ever cut off. Their longest answer was 797 tokens.

Before the run I had set a rule that truncation above 20% fails the pilot, so E4B failed it. I did not raise the cap and rerun on the spot, because changing a setting after seeing results is how a small pilot turns into a story. Raising the cap is the obvious next step, and it would be a new run with its own label.

## What this does not show

No ranking. Forty questions and one run give intervals 17 to 25 points wide. No scaling claim either: four models from two families, trained differently, are not a size ladder.

There is no real Gemma E4B accuracy here. The 10% is depressed by my own token cap. Nothing about other quantizations, other prompts, or models with thinking turned on. Nothing about repair loops or multiple samples. And it is not one clean session: the answers came from two Colab sessions, and I did not measure how much run to run noise greedy decoding has on this setup.

## What I will do next

I will first rerun the Qwen 7B pilot on a GPU that I check is actually doing the work before any model request. If that run passes its checks, I can continue the size ladder, including a larger token cap for Gemma E4B. Until then I would not pick a model from this table.
