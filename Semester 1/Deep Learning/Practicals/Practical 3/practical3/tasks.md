# Tasks — Practical 3, Phase B, Track 2

- **Starting point:** the notebook as provided, copied from the parent folder with `nomsCatalunya.txt` next to it.
- One task at a time, in order, following `aiRules.md`. Cell numbers and signatures are in `architecture.md`; FR numbers in `spec.md`.
- After every task the whole notebook must run from a fresh kernel, with the provided cells unchanged.

## Phase 1 — Setup

- [x] **1.1** Configuration and data (cells 1–2). Check: FR1, FR2.
- [x] **1.2** Parameter counts (cell 3). Check: FR3.
- [x] **1.3** Training versus generation, with a temporary script; nothing is added to the notebook. Copy the two provided loops so that they return logits, use the initial weights and `BOS` + "girona", and compare every position, with and without the mask. Check: FR4.

## Phase 2 — Runs

- [x] **2.1** `run_experiment` (cell 4). Check: a temporary 3-step run of the one-layer model gives three finite losses and 100 samples, and a second one repeats them exactly.
- [x] **2.2** The three runs (cell 5). Check: FR5; report the time of each.
- [x] **2.3** Loss curves (cell 6). Check: FR6; look at the plot.

## Phase 3 — Comparison

- [x] **3.1** Main table and steps table (cells 7–8). Check: FR7, FR8; recount the values in a different way in a temporary cell.
- [x] **3.2** Samples (cell 9). Check: FR9.

## Phase 4 — Review

- [x] **4.1** Run the whole notebook twice and compare; compare the results with the reference in `log.md`; check that the documents match the code; report the criteria of `spec.md` §5. Remind the user that the write-up, the final question and the "Before you submit" list are theirs.
