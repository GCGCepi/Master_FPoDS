# Project tasks — Practical 3: microGPT, a Transformer from scratch in NumPy (Phase B, Track 2)

Rules:

- **One task at a time**, in order, following `aiRules.md`. After each task, mark it `[x]` and wait for the user's confirmation.
- Each task completes cells of `PhaseB_Individual_Coding.ipynb` in the Track 2 part: a Markdown cell explaining the block, then the code cell(s). Names, signatures and shapes follow `architecture.md`; FR numbers refer to `spec.md`.
- After every task, **"Restart kernel and run all" must work**. No provided cell is edited, and the cells of the other tracks stay as the notebook left them.
- Each task has a **Check**. Outside the training section, the check is written in the code cell as `assert` statements after printing the values involved. The training section has no checks in the notebook (see tasks 2.1–2.2); its correctness is verified by the assistant and then checked once, in task 5.1.
- Mark ★ = key concept: up to about 10 lines of Markdown. Otherwise 2–4 lines.

## Phase 0 — Setup

- [ ] **0.1** Copy `PhaseB_Individual_Coding.ipynb` and `nomsCatalunya.txt` into `practical3/`. Run the provided cells and the sanity-check run unchanged and report what they print.
  - Check: the sanity-check run finishes; its output is read, not judged. The names, arguments and parameter layout of the provided functions were already checked against `architecture.md` (`log.md` §5); report anything that no longer matches.
- [ ] **0.2** ★ Track 2 setup: `import os, zlib, time`, `CONFIG` with seed 112358, `results/`, and the data loaded with `load_dataset(seed=CONFIG["seed"])` (the provided cells keep their seed 42).
  - Check: FR1, FR2.

## Phase 1 — Parameter counts

- [ ] **1.1** ★ `n_parameters`, and the count and layer-name check of the three depths with the provided `initialize_parameters`. The Markdown explains where each of the 196,608 parameters per layer sits, and why depth needs no change to the provided code.
  - Check: FR3.
- [ ] **1.2** Training versus generation for each depth.
  - Verify (assistant, not left in the notebook): the temporary cell of `architecture.md` §4.3 prints `max │difference│` of the logits for `n_layer ∈ {1, 3, 6}`. Delete the temporary cell and report the numbers (FR4).

## Phase 2 — Runs (training section)

- [ ] **2.1** ★ `run_experiment`: the identical-conditions training of one model with the provided `train`, the per-step losses, the time, the parameter count, the data checksum and the 100 samples. The Markdown before it explains why only `n_layer` changes, what each seed fixes (the shuffle, the initial weights, the sampling), and why each step's loss is already a held-out loss.
  - Verify (assistant, not left in the notebook): a temporary 3-step run of the one-layer model gives three finite losses, one stored per step, and stores the settings of `architecture.md` §4.4. Delete the temporary cell and report the numbers.
- [ ] **2.2** `run_cached`, `RUNS`, and the three runs `layers1_s112358`, `layers3_s112358`, `layers6_s112358`.
  - Verify (assistant, not left in the notebook): a second call of `run_cached` on a run loads arrays equal to the first, and `RUNS` has three entries. Check (in the report): three output lines only, each `computed` on a clean `results/`; the run time of each.
- [ ] **2.3** `plot_losses`: one plot with the per-step and moving-average losses of the three runs, and one printed line per run.
  - Check (in the report): FR7; no value appears twice in the training section's output.

## Phase 3 — Comparison

- [ ] **3.1** ★ `print_table`, the comparison table with the reference loss and the steps to reach it, and the "Reading" lines.
  - Check: FR8.
- [ ] **3.2** The samples of the three depths: 10 printed per depth, the seed and temperature printed once.
  - Check: FR9.

## Phase 4 — Notes

- [ ] **4.1** Bullet notes under the notebook's Track 2 write-up cell, grouped by its three questions; the cell is left for the user.
  - Check: FR10.
- [ ] **4.2** Bullet notes under "Adapting microGPT to a new problem": the seven questions, with a sub-bullet each for Task A and Task B. Read `training.jpg` and `microGPT_tutorial.md` first to name the boxes correctly. The template cell stays empty.
  - Check: FR11.

## Phase 5 — Final checks

- [ ] **5.1** The final-checks cell with the short output.
  - Check: FR12.
- [ ] **5.2** Final review: delete `results/`, "Restart kernel and run all", note the runtime; tick `spec.md` §6; check that `spec.md` and `architecture.md` match the code; update `log.md`.
  - Check: every criterion ticked; outputs saved and visible; a second run with the cache filled retrains nothing.
