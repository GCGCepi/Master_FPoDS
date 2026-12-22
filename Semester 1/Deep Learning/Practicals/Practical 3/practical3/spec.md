# Specification — Practical 3, Phase B, Track 2: architecture ablation

## 1. Objective

In `PhaseB_Individual_Coding.ipynb`, train the provided character-level GPT three times on the Catalan place names, changing **only `n_layer`: 1, 3 (the baseline) and 6**, and compare training loss, speed and generated names. A lower loss is not the same as a better name.

**Fixed:** seed 42, 3,000 steps, `n_embd = 128`, `n_head = 8`, `block_size = 128`, and the defaults of `train` (Adam, learning rate 0.001 decaying linearly to 0) and of `sample_names` (temperature 0.5).

## 2. Scope

- **In:** the Track 2 cells that replace the stub cell: configuration, data, parameter counts, three runs, loss plot, two tables, samples.
- **Out:** editing provided cells, the other tracks, Phase A, other hyperparameters or seeds, saving runs to disk, a final-checks cell.
- **The user's alone, with no text or notes from the assistant:** the Track 2 write-up and "Adapting microGPT to a new problem".

## 3. Requirements

Checks marked *(assert)* stay in the notebook as short `assert` lines after the printed values. Those marked *(temporary)* are run by the assistant outside the saved notebook. They test correctness, never the size or direction of a result.

| | Requirement | Check |
| --- | --- | --- |
| **FR1** | One `CONFIG` dictionary holds every setting of the track. | Depths are `[1, 3, 6]` *(assert)* |
| **FR2** | Load the data with the seed; print names, vocabulary, first three training names and how many of the first 3,000 repeat an earlier one. | 297,292 names, 208,252 distinct, 65 tokens, `BOS = 64` *(assert)* |
| **FR3** | Count the parameters of each depth. | `33,024 + 196,608 · n_layer`; `6 · n_layer` per-layer matrices, `layer0` to `layer<n−1>` *(assert)* |
| **FR4** | Training and generation compute the same logits at every depth. | Largest difference over all positions is rounding-level; removing the mask makes it large *(temporary)* |
| **FR5** | Three runs under identical conditions; only `n_layer` differs. Store the losses, training time, parameter count and 100 samples. | 3,000 finite losses per run; three-layer losses identical to the provided sanity-check run *(temporary)* |
| **FR6** | One plot of the three loss curves, per step and as a 100-step mean, and one printed line per run. | Three curves of 3,000 finite values *(temporary)* |
| **FR7** | Main table with "Reading" lines, one row per depth. | Finite values; final loss equals the mean of the last 100 losses; reference loss reached within 3,000 steps *(assert)* |
| **FR8** | Second table: steps and approximate seconds to reach losses 2.2, 2.0, 1.8 and the reference loss. | A lower loss is never reached earlier *(assert)* |
| **FR9** | Print the first 10 samples of each depth, in order, not selected by hand. | 100 samples per run, vocabulary characters only, same sampling settings *(assert)* |

## 4. Quality

- `numpy`, `autograd`, `matplotlib` and `time` only; CPU.
- Two executions give the same numbers, except the training times.
- A short Markdown cell before each code cell, short docstrings, clear names, English.
- Claims stay the size of the evidence: one seed, one factor, three values.

## 5. Acceptance criteria

- [ ] The notebook runs top to bottom without errors, with outputs visible.
- [ ] FR1–FR9 are met and the provided cells are unchanged.
- [ ] The results match the reference in `log.md`, except the times.
- [ ] The documents match the code.
