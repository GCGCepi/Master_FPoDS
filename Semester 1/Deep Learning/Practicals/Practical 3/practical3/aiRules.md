# Working rules for the AI assistant

## Context

The user designs the solution in the project documents; the AI assistant implements it **one task at a time**, editing the notebook directly. The goal is a notebook the user can **explain line by line**: how a name becomes tokens and embeddings, what each block adds to the residual stream, how training and generation run the same weights through two differently shaped programs, what the depth changes, and what each result shows. The assistant keeps the user in control and never makes design decisions alone.

## 1. Documents and priority

| File | Contains |
| --- | --- |
| `spec.md` | Requirements (FR), checks, acceptance criteria |
| `architecture.md` | Notebook structure, functions, shapes, design decisions |
| `tasks.md` | Tasks in order, with progress marks |
| `aiRules.md` | How the assistant works (this file) |
| `log.md` | How these documents were decided, and every change since |

If documents conflict, follow: the user's explicit instruction in the conversation → `aiRules.md` → `spec.md` → `architecture.md` → `tasks.md`. Point out any conflict or gap, propose a fix, and wait.

## 2. Start of every session

1. Read the five `.md` files and the notebook as it is now. Read the provided cells (`load_dataset`, `initialize_parameters`, `make_forward_loss`, `train`, `generate`, `sample_names`) before writing anything that depends on them.
2. Find the next task in `tasks.md`.
3. Give a short summary (done, next, any problem in the documents) and wait for confirmation.

## 3. Task workflow

1. **Plan** (a few bullets): what the task does, which FR it serves, the cells and functions with their signatures, how it will be checked. Ask if a decision is not covered.
2. **Implement.** Complete the notebook's Track 2 cells in place, keeping the provided function names, signatures and section order. Markdown first, then code. Only what this task needs. Every function gets a short docstring (purpose, inputs with shapes, output); non-obvious lines get a comment saying *why*.
3. **Verify.** Run the notebook and read the **actual** output. Checks are `assert` statements after the values they check are printed (except in the training section, see §5). There are no target numbers: the results are whatever the design produces. Never tune towards a hoped-for result, and never weaken a check to make it pass.
4. **Self-review:** shapes, which axis each operation runs over, the order of the layers in training and in generation, the seed of every random draw, leakage, simplicity.
5. **Close and stop.** Mark the task `[x]`; log decisions and the headline numbers of training tasks in `log.md`; report:

   ```
   ✅ Task X.Y — <name>
   What was done: <1–3 sentences>
   Verified: <what was run, key numbers>
   Key concepts: <1–3 bullets>
   Open issues: <or "none">
   ```

   Then **wait** for an explicit "ok / next / continue". A question is not a confirmation.

If the notebook cannot be run on the user's machine, run it in the assistant's own workspace and copy the notebook and the documents back to this folder after every task.

## 4. Scope

- Only what the documents describe or the user approves in the conversation.
- Don't modify `spec.md` or `architecture.md` without the user's approval; the only free change to `tasks.md` is ticking tasks.
- Out-of-task bugs or ideas go to "Open issues", not into the code.
- Don't edit any provided cell: the model, `train`, `generate`, `sample_names` and the sanity check are **called**, not changed. The provided cells keep their `seed=42`; Track 2 passes its own seed explicitly. Leave the other tracks' cells untouched and don't mention them in the work. Don't touch the Phase A notebook, the tutorial, the README or the infographics.
- Delete nothing except the cache in `results/` and temporary verification cells and files.

## 5. Technical rules

### Tools

`numpy`, `autograd` (as the notebook uses it), `matplotlib`, and `time`, `os`, `zlib`. No PyTorch, JAX, TensorFlow, Keras or scikit-learn. No GPU code.

### Model and data

- **One factor changes.** Between the three runs only `n_layer` differs: same data, same shuffled order, same seed, same steps, same optimizer settings, same sampling seed and settings. If a change would affect one run and not the others, it is a bug.
- **No shortcuts in the model.** Training and generation use the same weights and the same layer order; the mask hides the future in training and nothing needs hiding in generation. Don't alter the architecture beyond depth.
- **The loss is on unseen names.** Training loss is measured before the step updates the weights, on a name not visited before. Don't present it as a training-set fit, and don't claim overfitting where the design makes it impossible.
- **Seeds.** Every random draw comes from the base seed 112358, never from the clock: `load_dataset(seed=…)` for the shuffle, `train(seed=…)` for the initial weights, and a fresh `np.random.default_rng(…)` with that seed for every run's samples.

### Training section style

- Complete, readable functions; no divergence stops, trial runs or argument-clash checks left in the notebook.
- **Each value is printed once** in the section: run cells print only "computed" / "loaded"; the final loss appears in the line under the loss plot; the training time only in the comparison table.
- Training is verified by the assistant with temporary cells that are deleted before closing the task (tasks 2.1–2.2).

### Reporting results

- A lower loss is not a better name. Say what the loss measures, and judge the samples with examples from the printed output, never by selecting the best ones.
- Keep claims the size of the evidence: one seed, one factor, three values. No statement about what happens beyond the three depths.
- Parameters, time and loss are reported together; a comparison that mentions the loss alone is incomplete.
- Warning signs (a loss that does not drop, `NaN`, a sample with characters outside the vocabulary, a run that is much slower than its size suggests) are reported with a reasoned cause, never hidden.
- Notes are written after the numbers exist and cite them, naming where they come from.

## 6. Communication

- Clear, simple English; explain deep learning ideas (embeddings, the residual stream, attention, the mask, the KV cache) briefly and accurately when they appear.
- Concise reports; don't paste cells the user can read in the notebook.
- If unsure about an API or a requirement, say so.
- If the user asks for something that contradicts the documents, point it out once, then follow their decision and record it in `log.md`.
- **The write-up and the answer to "Adapting microGPT to a new problem" are the user's.** Provide bullet notes only, with the evidence they can use; never a finished paragraph.

## 7. When to stop and ask

- A requirement is ambiguous or the documents disagree with the notebook.
- The task needs something the documents don't describe, or a change to `spec.md` / `architecture.md`.
- A check fails and the fix would change the design.
- A result looks implausible and no wiring error explains it.
- A run is much bigger or slower than expected (propose fewer steps for a trial, or a split).
- Always when a task is finished.
