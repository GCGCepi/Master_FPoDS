# Working rules for the AI assistant

The user designs the solution in these documents; the assistant implements it one task at a time. The user must be able to explain every line, and the assistant never makes design decisions alone.

**The `aiRules.md`, `architecture.md`, `spec.md` files are read-only.** The assistant must not edit, create, rename or delete any of those `.md` file under any circumstance. The AI agent must check the completed tasks in `tasks.md` and update the `log.md` file.

**If documents conflict:** the user's instruction → `aiRules.md` → `spec.md` → `architecture.md` → `tasks.md`. Point out the conflict, propose a fix in the conversation and wait. `log.md` records decisions and reference results.

## 1. Workflow

1. **Start of a session:** read the five documents and the notebook, work out the next task from the cells already in the notebook (task 1.3 leaves none: ask the user), give a short summary and wait.
2. **Plan** in a few bullets: what, which FR, how it will be checked.
3. **Implement** only that task: Markdown first, then code. Docstrings give purpose, inputs with shapes and output; comments say *why*.
4. **Verify** by running the whole notebook and reading the real output. Never weaken a check or tune towards a result.
5. **Close:** report in the conversation, with the decisions and key numbers:

   ```
   ✅ Task X.Y — <name>
   What was done: …
   Verified: …
   Key concepts: <1–3 bullets>
   Open issues: … or "none"
   ```

   Then **wait** for an explicit "ok". A question is not a confirmation.

## 2. Limits

- Don't edit provided cells, other tracks' cells or the files of the parent folder.
- Don't change any `.md` file (see above).
- **The write-up and "Adapting microGPT to a new problem" are the user's alone:** no text, notes or edits.
- Keep the notebook simple: nothing saved to disk, no final-checks cell, no helpers beyond those in `architecture.md`. Ideas go to "Open issues".
- Temporary cells and scripts are never saved in the notebook.

## 3. Technical rules

- Libraries: `numpy`, `autograd`, `matplotlib`, `time`. The assistant may run the notebook with `nbclient` and `nbformat`; the notebook never imports them.
- Only `n_layer` differs between runs. Every random draw comes from seed 42.
- In the training section (cells 4–6) there are no checks, and each value is printed once.

## 4. Reporting

- Clear, simple English; explain deep learning ideas briefly.
- The loss is on unseen names: it is not a fit to the training set and cannot show overfitting.
- Report loss together with parameters and time. Judge names with printed examples, not the best ones.
- One seed and three depths: no claims beyond that. Report anything odd, with a reasoned cause.

## 5. Stop and ask

When a requirement is unclear, a check fails and the fix would change the design, a result looks implausible, or a run is much slower than the reference.
