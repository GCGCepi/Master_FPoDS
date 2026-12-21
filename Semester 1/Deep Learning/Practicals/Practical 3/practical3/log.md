# Log

This folder holds the project documents for Practical 3 (microGPT), Phase B, Track 2. It uses the same methodology as the previous practical: five documents (`spec.md`, `architecture.md`, `tasks.md`, `aiRules.md` and this log) that the user designs and an AI assistant follows one task at a time. This log records what was decided, by whom, and every change after implementation starts.

## 1. What was carried over and what changed

Carried over from the previous practical's documents:

- The structure of the five files, the `FR` requirements with a **Check** each, the acceptance criteria, and the task rules (one task at a time, wait for the user's confirmation, "Restart kernel and run all" must keep working).
- The reporting block at the end of each task and the rule that the assistant stops and asks when documents and notebook disagree.
- **No expected results.** The documents describe what to build, never the numbers a correct run should give. Checks verify correctness (counts, shapes, equality of settings, absence of leakage), not the size or direction of a result.
- The user's own parts stay the user's: the assistant provides bullet notes for the write-up and for the final question, never the text.
- The training section is written for reading results: complete functions, no failsafes left in the notebook, each value printed once. Training is verified with temporary cells that are deleted.

Changed:

- The physics of the previous practical (conservation law, hidden consumption, Options 1–4) does not apply. The rules about the model now concern a Transformer: one factor changes between runs, training and generation must use the same weights and layer order, and the training loss is measured on unseen names.
- There is **one** set of documents. The previous practical was first written at a simple and at a complex level and filtered section by section; this one was written once, aimed at the assignment's grading criteria (correct implementation 32 %, fair experiment 16 %, quality of analysis 24 %, code clarity 8 %, adapting the model to a new problem 20 %).
- Phase A (group questions, not graded, no code) is done separately and is not part of the tasks.

## 2. Decisions taken with the user (2026-12-21)

| Question | Decision |
| --- | --- |
| Which Phase B track | **Track 2, architecture ablation.** The other three tracks are not mentioned in the documents or in the work. |
| One set or simple/complex versions | One set. |
| Base seed | **112358**, replacing the assignment's `seed=42` for shuffling, initialization and sampling. |
| The final question ("Adapting microGPT to a new problem") | Bullet notes only, for both options (conditional generation and classification); the user writes the answer. |

## 3. Decisions taken in the documents, open to change

These were chosen by the assistant while writing the documents, because the assignment leaves them open. The user can change any of them before implementation; a change goes in §6.

- **Ablated factor and values.** `n_layer ∈ {1, 3, 6}`, with 3 the notebook's baseline. Depth was chosen over `n_head` (which leaves the parameter count unchanged at fixed `n_embd`) and `n_embd` (which changes every shape). If another factor or other values are wanted, the parameter formula (`architecture.md` §4.2), FR3, FR12 and the run names change; the rest is unaffected.
- **Three runs, the middle one at the baseline.** The baseline is trained again under the same code path rather than reusing the sanity-check run.
- **Same seed in every run,** so every depth trains on the same names in the same order.
- **Samples and the measure of memorizing.** 100 names per run are generated and the first 10 are printed (the notebook asks for 10). The table reports the share of the 100 found among the file's names, plus the number of distinct samples. Quality of a name is left to the write-up, with examples.
- **"Fastest to a given loss."** The notebook's write-up asks it. The table gives the steps each run needs for its moving average to reach the highest of the three final losses.
- **No validation set.** By the assignment's design every training loss is measured on a name the model has not seen.
- **The write-up cell** gets bullet notes only, like the final question, because the assignment grades it as the user's analysis. If the user wants the assistant to write that interpretation, the change is to FR10.
- **Folder name** `practical3/`, inside `Practical 3/`, after the pattern of the previous practicals.

## 4. Numbers in the assignment

The assignment states a few numbers. How each is used:

| Number | Use |
| --- | --- |
| 297,292 names; 208,252 distinct after lower-casing; vocabulary of 65 | Facts about the data. Asserted in FR2 and used for the "already in file" measure. |
| 622,848 parameters at `n_layer = 3` | A fact about the model. With the embedding sizes (128, 128, 65) it gives the per-layer count of 196,608 and the formula `33,024 + 196,608 · n_layer` (`architecture.md` §4.2), asserted in FR3 and FR12. |
| `log(65) ≈ 4.17` for a uniform guess | Printed next to the untrained loss for reference; not asserted. |
| "A converged baseline sits around 1.4–1.6" | **Not used.** It is a result, not a requirement; no check or note is written against it. |

## 5. Documents checked against the notebook (2026-12-21)

The documents were first written from the assignment's description alone, because the provided notebook was not attached. The same day the notebook was read and the documents were corrected. What differed from the first draft:

- **Depth needs no refactor.** `train` already takes `n_layer`, `n_embd`, `block_size` and `n_head`, and the model code loops over layers. The task that made depth a parameter became a parameter-count check (FR3, task 1.1).
- **Seeds live in three places.** `load_dataset(seed=…)` shuffles the names, `train(seed=…)` initializes the weights, and the sampling generator is passed to `sample_names` from outside. All three now receive 112358. The provided sanity-check cell keeps its 42 and is not edited; Track 2 reloads the data with its own seed.
- **No logits are returned.** `forward_loss` returns the loss and `generate` returns a name, so the training-versus-generation comparison needs copies of the loops. It became an assistant-run check with a temporary cell (FR4, task 1.2), and the sixth final check was replaced by one on the integrity of each run.
- **Optimizer.** Adam with learning rate 0.001 decaying linearly to zero over `num_steps`; the defaults are used, not copied into `CONFIG`.
- **Samples.** The notebook's Track 2 asks for 10 names per value with the same seed. The documents generate 100 and print 10.
- **Write-up questions.** The notebook asks which value trained fastest to a given loss, whether more capacity gave better names or only a lower loss, and whether the largest setting shows memorizing. FR8 and FR10 were reorganized around them.
- **Final question.** The notebook has the user choose one of Task A or Task B and answer seven numbered questions in a template cell. FR11 and the notes are organized by those questions, for both tasks.
- **Confirmed unchanged:** the parameter layout (`wte`, `wpe`, `lm_head`, and per layer `attn_wq/wk/wv/wo`, `mlp_fc1/fc2`, no biases), the count 622,848 at three layers, `docs[step % len(docs)]`, and the name `BOS` with `vocab_size = 65`.

## 6. Implementation

(Entries added by the assistant as tasks are completed.)
