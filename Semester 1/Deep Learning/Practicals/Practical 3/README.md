# Practical 3 — microGPT: A Transformer from Scratch in NumPy

A two-phase assignment on **how a GPT actually works**. Students first take apart a complete, working character-level GPT, trained on Catalan place names, until they can explain every block of code. Then they change one piece of it, measure what the change buys them, and explain how they would adapt the model to a different problem.

The point is not to get the lowest loss. It is to see that training and generation run the *same* parameters through two differently shaped programs, and that a lower loss number is not the same thing as a better name.

---

## The task

The dataset is `nomsCatalunya.txt`, with one Catalan place name per line (`Almacelles`, `Abocador de Can Planes`, `Barcelona`, …). The model learns one thing: **given the characters so far, predict the next one.** Sample from that prediction, feed the sample back in, and repeat: the result is a new, plausible-sounding name.

| Fact              | Value                                         |
| ----------------- | --------------------------------------------- |
| Names in the file | 297,292 (208,252 distinct after lower-casing) |
| Name length       | 15.9 characters on average, 98 at most        |
| Vocabulary        | 64 characters + 1 `BOS` token = **65**        |
| Parameters        | 622,848                                       |

Tokenization is character-level. A single `BOS` id marks both the start and the end of a name:

```
"laia"  ->  [BOS, l, a, i, a, BOS]     (as integers, not letters)
```

Each id is then turned into a vector of 128 numbers, its **embedding**, by looking up one row of the table `wte` (token embeddings). It is the same idea as a word embedding, but for characters: the model learns these vectors during training. A second table, `wpe` (positional embeddings), gives each position 0, 1, 2, … its own vector, and the two are added. That sum is `x`, where the **residual stream** starts (the code normalises it once with `rmsnorm` before the first block).

> **The residual stream** is the name for `x` as it travels through the model. Each attention and MLP sub-block reads a normalised copy of `x`, computes something, and *adds* its result back: `x = x + attention(rmsnorm(x))`, then `x = x + mlp(rmsnorm(x))`, once per layer. `x` is never replaced, only added to, so it keeps the same shape from the embeddings all the way to `lm_head`. Think of it as a shared workspace that every block reads from and writes to. That is also why every sub-block must output exactly `n_embd` = 128 numbers per position: otherwise its result could not be added back.

Every tensor shape in the model follows from five numbers:

| Symbol       | Value                  | Controls                                                                                |
| ------------ | ---------------------- | --------------------------------------------------------------------------------------- |
| `n_layer`    | 3                      | stacked transformer blocks                                                              |
| `n_embd`     | 128                    | embedding size: the length of each token's vector, and the width of the residual stream |
| `block_size` | 128                    | maximum sequence length (rows of the positional embedding table `wpe`)                  |
| `n_head`     | 8                      | parallel attention heads                                                                |
| `head_dim`   | `n_embd / n_head` = 16 | width of each head                                                                      |

**Why the baseline cannot overfit.** Each training step takes the next name in the list (`docs[step % len(docs)]`). The file has 297,292 names, so a 3,000-step run (Phase B) uses only the first 1% of them, and a 10,000-step run (Phase A) about 3%. The model never sees the same name twice.

At each step, the loss is computed *before* the model learns from that name, so every training loss value is measured on a name the model has never seen. In other words, it is already a held-out loss. Overfitting means memorising the training names, so that their loss falls well below the loss on new names, and that needs repetition. Here there is none.

That is why Track 3, which is about fighting overfitting, trains on only 200 names. Going through them several times makes the model memorise them, and a gap opens between the training loss and the loss on unseen names.

## One set of weights, two programs

microGPT uses the same trained weights in two different ways, and the code for each looks quite different. Two of the infographics show them: `training.jpg` and `generation.jpg` (the third, `attention.jpg`, zooms into the attention step of the first).

- **Training** (`forward_loss`) shows the model a whole name at once. For `"laia"` it gets 5 input tokens, `BOS l a i a`, and makes 5 predictions in a single pass: after `BOS` it should predict `l`, after `BOS l` it should predict `a`, and so on, up to `BOS` (end of name) after the last `a`.
- **Generation** (`generate`) has no name to look at: it builds one. It feeds in one token, predicts the next one, samples it, and feeds it back in, one step at a time.

The table compares them. `T` is the number of input positions in the name being trained on (5 for `"laia"`). `t` is the number of tokens generation has processed so far, including the current one.

|                                    | Training                                                                            | Generation                                                                   |
| ---------------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| What goes in                       | a whole name: `T` tokens at once                                                    | one token per step                                                           |
| Embedding lookup                   | `wte[input_ids] + wpe[0:T]`: one embedding per position                             | `wte[token_id] + wpe[pos]`: one embedding                                    |
| Shape of `x` (the residual stream) | `(T, 128)`: one row per position                                                    | `(128,)`: a single vector                                                    |
| Attention scores                   | `(n_head, T, T)`: every position scored against every position                      | `(n_head, t)`: the new token scored against the `t` tokens so far            |
| How the future is hidden           | a `(T, T)` mask sets the scores of later positions to `−1e10`, so they get weight 0 | nothing to hide: later tokens have not been generated yet                    |
| What is kept between steps         | nothing: each name is processed from scratch                                        | the keys and values of every earlier token, in each layer (the **KV cache**) |
| What comes out                     | the loss: one number saying how wrong the `T` predictions were                      | one sampled character, which becomes the next input                          |

**Why training needs the mask.** Training sees the whole name at once, so the position holding `l` could simply look one step ahead at `a`, the very character it has to predict. The mask forbids that: each position may only attend to itself and to earlier positions. That is what makes it fair to train all 5 predictions in one pass.

**Why generation needs no mask.** When generation processes a token, the tokens after it do not exist yet. There is nothing in the future to hide.

**Why the KV cache.** At each step, the new token's query is compared with the keys of all earlier tokens, and their values are mixed by the resulting weights. Those keys and values were already computed at earlier steps, and they never change, because earlier tokens cannot see later ones. So `generate` stores them for each layer and only computes `q`, `k`, `v` for the new token. Without the cache, every step would redo the work for the whole prefix.

**Same predictions either way.** Thanks to the mask, both programs compute exactly the same thing. The logits (the scores for the next character) that the training pass computes at the last `a` of `"laia"` are the same, up to rounding, as the ones generation computes when it processes that `a` after `BOS l a i`.

## The four Phase B tracks

|                              | What changes                                                       | Retrain?                     | Compare on                                      |
| ---------------------------- | ------------------------------------------------------------------ | ---------------------------- | ----------------------------------------------- |
| **1. Sampling strategies**   | sampling step only: temperature vs **top-k** vs **top-p**          | no — reuses baseline weights | 20 names per strategy, same seed                |
| **2. Architecture ablation** | one of `n_layer`, `n_head`, `n_embd`, at 3 values                  | yes, 3 runs                  | loss curves on one plot + samples               |
| **3. Regularization**        | AdamW-style weight decay + dropout (attention weights, MLP hidden) | yes, 2 runs on 200 names     | held-out loss on 50 unseen names                |
| **4. Coarser tokenizer**     | top-50 character bigrams added to the vocabulary                   | yes, 1 run                   | loss **per character**, not per token + samples |

Students complete **exactly one** track, including its write-up cell. Everybody also answers one question in text, with no code: how to adapt microGPT to a new problem, either conditional generation (a place name from a given province) or classification (the province of a place name).

---

## Files

| File                                  | Role                                                                                                                                                                                                                            |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PhaseA_Understanding_microGPT.ipynb` | **Phase A** — complete, runnable model code with explanations; no coding. Ends with eight group questions to understand the code (not graded). |
| `microGPT_tutorial.md`                | A step-by-step tutorial on microGPT, built around the three infographics. Read it before or alongside Phase A. |
| `PhaseB_Individual_Coding.ipynb`      | **Phase B** — individual take-home. The same model refactored into functions (`train`, `generate`, `sample_names`), a sanity-check run, `TODO` stubs for the four tracks, and a final question on adapting microGPT to a new problem.                                                   |
| `nomsCatalunya.txt`                   | The dataset. Must sit in the same directory as the notebooks.                                                                                                                                                                   |
| `training.jpg`           | One training step on `"laia"`, block by block: numbered boxes 1–16, the residual stream, and the shape of every output. Used in Phase A. |
| `attention.jpg`          | Attention step by step (boxes 6–11): the formula `softmax(Q·Kᵀ/√dₖ + M)·V` on one head of `"laia"`, then the 8 heads side by side. Used in Phase A. |
| `generation.jpg`         | One step of generation (box 17): the embedding, the residual stream, the KV cache and sampling. Used in Phase A. |

## How the two phases fit together

**Phase A (in groups, no code).** Read the tutorial and the notebook with the three infographics at hand. The assignment at the end of the notebook is eight questions to discuss in groups and answer in text, from the `BOS` token to the KV cache. It is not graded: its purpose is to make sure everybody understands how the code works. Phase B assumes Phase A.

**Phase B (at home, individual, ~3–4 h).** Run the baseline sanity check, pick one track, complete its `TODO` cells, and fill in the write-up using your own numbers. Then answer the question at the end of the notebook, "Adapting microGPT to a new problem": choose conditional generation or classification and explain, in text, how you would change microGPT to solve it. Submit the notebook run top to bottom with outputs visible.

| Phase B criterion                                 | Weight |
| ------------------------------------------------- | ------ |
| Code runs end to end, correct implementation      | 32%    |
| Fair experiment (fixed seed, comparable settings) | 16%    |
| Quality of analysis in the write-up               | 24%    |
| Code clarity                                      | 8%     |
| Adapting microGPT to a new problem                | 20%    |

## Setup

There is no JAX and no GPU code here: `autograd` differentiates plain NumPy, and every loop is eager Python, so a CPU is all you need. Randomness is seeded throughout (`seed=42` for shuffling and initialization; explicit `np.random.default_rng` generators for sampling in Phase B), so runs are reproducible.

## Metrics

| Metric             | Formula                                          | Answers                                     |
| ------------------ | ------------------------------------------------ | ------------------------------------------- |
| Training loss      | `−mean(log p(next char))` over one name, in nats | Is it learning?                             |
| Smoothed loss      | mean of the last 100 steps                       | Has it converged?                           |
| Held-out loss      | same loss on names never trained on, dropout off | Does it generalise? (Track 3)               |
| Loss per character | per-token loss ÷ characters per token            | Can two tokenizers be compared? (Track 4)   |
| Samples            | names from `sample_names`, same seed             | Do they look like names — and are they new? |

A model guessing uniformly scores `log(65) ≈ 4.17`. A converged baseline sits around 1.4–1.6.

## Common pitfalls

- Masking the wrong triangle. The mask blocks `j > i` — the future, the upper triangle.
- Misplacing the norm. RMSNorm is applied *before* each attention and MLP sub-block, and the residual add uses the un-normalised `x`. There is no final norm before `lm_head`.
- Reading convergence off a single step. The loss depends on which name was drawn, so compare smoothed values (mean of the last 100 steps).
- Changing `num_steps` or `seed` between runs in Tracks 2 and 3, so the comparison no longer isolates the change.
- Leaving dropout on when computing the held-out loss, or folding weight decay into the gradient instead of subtracting `lr · weight_decay · param` directly (decoupled, AdamW-style).
- Building an empty top-p nucleus. The kept set must include the token that pushes the cumulative probability past `p`; otherwise a single very confident token leaves nothing to sample.
- Comparing per-token losses across tokenizers (Track 4), or reading memorized samples as good generalization (Track 3).
