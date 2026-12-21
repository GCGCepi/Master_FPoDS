# Project specification — Practical 3: microGPT, a Transformer from scratch in NumPy (Phase B, Track 2)

## 1. Objective

Complete `PhaseB_Individual_Coding.ipynb` (the provided notebook, in this folder) with **Track 2 — Architecture ablation**: train the same character-level GPT three times on the Catalan place names, changing **one** hyperparameter and nothing else, and compare the three models on **training loss** and on **the names they generate**. Then add notes for the final text question, "Adapting microGPT to a new problem".

The point of the practical is not the lowest loss. It is to see that a lower loss number is not the same thing as a better name, and that a fair experiment changes one factor at a time.

- **Ablated hyperparameter:** `n_layer` (number of stacked transformer blocks), at the three values `1`, `3` and `6`. `3` is the notebook's baseline; the other two are one block and twice the depth.
- **Everything else is fixed** at the notebook's defaults for `train`: `n_embd = 128`, `n_head = 8`, `block_size = 128`, the optimizer (Adam, learning rate 0.001 decaying linearly to 0) and its other settings, 3,000 steps, and the seed.
- **The model.** Character-level GPT: vocabulary of 65 (64 characters + one `BOS` token that marks the start and the end of a name), token and positional embeddings added into a residual stream, `n_layer` blocks of causal self-attention and MLP, and a final projection (`lm_head`) to the 65 logits. `train` shows the model a whole name at once with a causal mask; `generate` feeds one token at a time and keeps a KV cache.

## 2. Scope

### In scope

- The Track 2 cells of the notebook: configuration, parameter counts, three training runs, one loss-curve plot, a comparison table, generated samples, notes for the track's write-up, and a cell of final checks.
- Notes (bullets only) for the final question, for both tasks: A (conditional generation) and B (classification).
- Re-running the notebook from top to bottom with outputs visible.

### Out of scope

- The other three tracks (sampling strategies, regularization, coarser tokenizer): they stay as the notebook left them and are not mentioned in the work.
- Ablating `n_head` or `n_embd`, ablating more than one hyperparameter, repeated seeds, learning-rate or hyperparameter search.
- Editing any provided cell, the data, the tokenizer, the optimizer or the sampling function. The provided functions are **called**, not changed.
- Phase A (the group questions, not graded): done separately, not part of the tasks.
- Writing the track's write-up and the answer to the final question: they are the user's. The assistant provides notes.

## 3. Inputs and outputs

| | Description |
| --- | --- |
| Data | `nomsCatalunya.txt`, one Catalan place name per line, next to the notebook. |
| Configuration | One `CONFIG` dictionary (values in `architecture.md` §4.0). Base seed **112358**. |
| Provided notebook | `load_dataset`, `initialize_parameters`, `make_forward_loss`, `train`, `generate`, `sample_names`, a sanity-check run, stubs for the four tracks, and the final question. |
| Outputs | Inline in the notebook: printed checks, one loss-curve plot, a table, samples, notes. One cached `.npz` per training run in `results/`. |

## 4. Functional requirements

Each requirement has a **Check**. The checks are written in the notebook as `assert` statements after printing the values involved, except in the training section (see FR5), whose correctness is verified by the assistant with temporary cells. The checks verify correctness (counts, equality of settings, leakage), **never** the size or direction of a result.

### FR1 — Configuration and seed

- One `CONFIG` dictionary holds every setting of the track: the base seed, the depths, the fixed architecture numbers, the number of steps, the number of samples generated and printed, the smoothing window, and `use_cache`.
- The base seed **112358** is passed explicitly to every provided function that takes a seed: `load_dataset(seed=…)` (the shuffle of the names), `train(seed=…)` (the initial weights), and `np.random.default_rng(…)` (the sampling). The provided sanity-check cell, which uses 42, is not edited; Track 2 reloads the dataset with its own seed.
- Check: the configuration is printed; the three depths are `[1, 3, 6]`; `results/` exists.

### FR2 — Data and vocabulary

- The dataset is loaded with `load_dataset(seed=CONFIG["seed"])` into `docs`, `uchars`, `char_to_id`, `id_to_char`, `BOS`, `vocab_size`.
- Check: the number of names, the vocabulary size and the number of distinct names are printed and asserted against the values the assignment states for the file (297,292 names; 65 tokens; 208,252 distinct after lower-casing). The first three training names are printed.

### FR3 — Parameter counts

- `n_parameters(params)` sums the sizes of every array in a parameter dictionary. The depth needs no change to the provided code: `initialize_parameters(rng, vocab_size, n_embd, block_size, n_layer)` and `train(..., n_layer=…)` already take it.
- Check, for each depth, on parameters initialized with `np.random.default_rng(CONFIG["seed"])`: the count equals `33,024 + 196,608 · n_layer` (622,848 for `n_layer = 3`); the number of per-layer matrices (names starting `layer`) equals `6 · n_layer`; the layers are numbered from `layer0` to `layer<n_layer − 1>`.

### FR4 — Same predictions in training and in generation (verified by the assistant)

- For each depth, the logits that the training pass produces at the last position of a short name equal, up to rounding, the logits `generate` produces when it processes the same prefix one token at a time. This is what makes the ablation meaningful: the depth changes the number of layers in **both** programs.
- The provided functions return only the loss and the sampled name, so this check needs copies of the two loops that return logits. It is therefore run by the assistant in a temporary cell, which is deleted afterwards; the result (`max │difference│` for each depth) is reported and logged, and nothing is left in the notebook.

### FR5 — Training under identical conditions

- Three runs, one per depth, with the notebook's `train`: the same 3,000 steps, the same optimizer and learning-rate settings (the function's defaults), the same dataset in the same shuffled order (hence the same name at the same step in every run), the same seed. The only difference between the runs is `n_layer`.
- Each run stores: the loss of every step (3,000 values), the training time in seconds (`time.time()` around the call to `train`), the parameter count, and its generated samples (FR9).
- No checks in the notebook's training section: the code stays focused on training. The assistant verifies it with a temporary cell (3 steps, finite losses, one loss per step, settings stored) that is deleted afterwards (`tasks.md` 2.1–2.2). Correctness is checked once, in FR12.
- **One output per fact:** run cells print only `computed` or `loaded from cache` per run; the final loss appears only in FR7's printed line; the training time appears only in FR8's table.

### FR6 — Runs and cache

- `run_experiment(name, n_layer, config)` trains one model and returns a dictionary with the items of FR5; `run_cached(name, n_layer, config)` saves and loads the result in `results/<name>.npz` and records the run in `RUNS`. Run names: `layers<n>_s<seed>`, for example `layers6_s112358`.
- Check: a second call loads arrays equal to the first one; `RUNS` has exactly three entries.

### FR7 — Loss curves

- One plot with the three runs: the loss of every step (thin, translucent) and its moving average over 100 steps (thick), the same colour per run, axes labelled, legend with the depth, a grid.
- Under the plot, one printed line per run: first-step loss, the mean of the last 100 steps, and the parameter count. Nothing else.
- Check: three curves of 3,000 points each; all values finite.

### FR8 — Comparison table

- One table, one row per depth: `n_layer`, parameters, final loss (mean of the last 100 steps), steps to reach the reference loss, training time (s), average length of the samples, share of the samples that are names already in the file (`architecture.md` §4.6 explains why this is the measure of memorizing), number of distinct samples.
- **Reference loss** (for "which value trained fastest to a given loss", one of the write-up's questions): the highest of the three final losses, so that every run reaches it. *Steps to reach it* is the first step at which a run's moving average (100 steps) is at or below it.
- Under it, printed "Reading" lines generated from the values: the ratio of the largest to the smallest parameter count, the ratio of the final losses, and the ratio of the training times, each written as a plain sentence.
- Check: all values finite; the final loss of each row equals the mean of that run's last 100 stored step losses; the steps to reach the reference loss are at most 3,000 for every run.

### FR9 — Samples

- After training, each run generates `CONFIG["n_samples"]` (100) names with `sample_names`, using a **fresh** `np.random.default_rng(CONFIG["seed"])` and the function's default temperature, so every depth draws from the same stream of random numbers. The table's sample measures use all 100; the first `CONFIG["n_print"]` (10), as the notebook's Track 2 asks, are printed for each depth, in order, and not selected by hand.
- Check: 100 samples per run; every character belongs to the vocabulary; the seed and settings are identical in the three runs (printed once).

### FR10 — Notes for the track's write-up

- Under the track's write-up cell, a bullet list of notes with the numbers from this notebook (naming where each comes from: the table, the plot, the samples), organized by the three questions the notebook asks: *which value trained fastest to a given loss*; *did more capacity produce better names or just a lower loss number*; *any signs of overfitting (memorizing training names) at the largest setting*. Also: what changed (one hyperparameter), the cost in parameters and time, what cannot be concluded from one seed and three values, and one idea of what to try next. The write-up cell stays as the user writes it.
- Check: the notes cite only numbers that appear in the notebook's output.

### FR11 — Notes for "Adapting microGPT to a new problem"

- Under the final question, a bullet list of notes organized by its seven numbered questions (data; input and target; what stays and what changes, going through the boxes of `training.jpg`; loss; mask, KV cache and sampling; using the trained model; checking that it works), for **both** tasks: A (conditional generation: a name from a given province) and B (classification: the province of a name). The user picks one task and writes the answer in the notebook's template cell, which stays empty.
- Check: the notes refer to the boxes of `training.jpg` and parts of microGPT as the notebook and the tutorial name them; no code.

### FR12 — Final checks

One code cell at the end of the track, checking over every run in `RUNS`:

1. Only `n_layer` differs between the three configurations.
2. Same seed, same names in the same order: the checksum of the names `docs[:steps]` that each run trained on is identical.
3. Parameter counts equal `33,024 + 196,608 · n_layer`.
4. The 3,000 steps do not wrap around the file (steps ≤ number of names), so every training loss is measured on a name not trained on before, and no overfitting by repetition is possible.
5. Sampling conditions are identical in the three runs (seed, temperature, number of samples).
6. Every run is complete: 3,000 finite losses, and every sample made only of vocabulary characters.

**Output:** one line per check (`✓ 1. …`, short plain words), then `All 6 checks passed.` No lists of arrays, names or run keys.

## 5. Non-functional requirements

- **Libraries.** `numpy`, `autograd` (through the provided functions), `matplotlib`, and `time`, `os`, `zlib` from the standard library. No JAX, PyTorch, TensorFlow or GPU code. A CPU is all that is needed.
- **Template fidelity.** No provided cell is edited. The Track 2 stub cell (`values = [...]`) is replaced by the track's cells; the notebook's own Track 2 Markdown and write-up cell stay. The other tracks' cells are left as provided.
- **Reproducibility.** Every run uses the base seed 112358. With `results/` deleted, two full runs give the same numbers.
- **Runtime.** CPU only; the six-layer run is the slowest. With the cache filled, the notebook re-runs without retraining.
- **Organization.** A Markdown cell before each code cell: 2–4 lines for simple steps, up to about 10 for key concepts. Every function has a short docstring (purpose, inputs with shapes, output). Names say what the variable is.
- **Honest reporting.** Notes are written after the numbers exist and cite them. Claims keep the size of the evidence: one seed, one hyperparameter, three values.
- **Language.** English.

## 6. Acceptance criteria

- [ ] The notebook runs top to bottom with an empty `results/` folder; every `assert` passes; outputs are visible.
- [ ] FR1–FR3: configuration, data facts and parameter counts as specified. FR4 verified by the assistant and logged.
- [ ] FR5–FR6: three runs under identical conditions, run and cache functions, no value printed twice in the training section.
- [ ] FR7–FR9: loss-curve plot with one printed line per run, comparison table with "Reading" lines, samples for each depth.
- [ ] FR10–FR11: notes under the write-up cell and under the final question; both answer cells left to the user.
- [ ] FR12: six checks pass with the short output.
- [ ] `spec.md`, `architecture.md` and `tasks.md` describe the code that was written; changes are recorded in `log.md`.
