# Project architecture — Practical 3: microGPT, a Transformer from scratch in NumPy (Phase B, Track 2)

How the requirements of `spec.md` are implemented: files, notebook structure, components, data flow, and design decisions. It describes what to build, not what the results should be.

Function names, arguments and the parameter layout below were checked against `PhaseB_Individual_Coding.ipynb` on 2026-12-21 (see `log.md` §5).

## 1. File structure

```
Practical 3/
├── PhaseB_Individual_Coding.ipynb   # the provided notebook (a copy goes in practical3/)
├── nomsCatalunya.txt                # the dataset
├── (PhaseA_…, microGPT_tutorial.md, README.md, the three infographics, …)  # provided, not touched
└── practical3/
    ├── spec.md            # what the notebook must do
    ├── architecture.md    # how it is organized (this file)
    ├── tasks.md           # what to do, in order, with progress marks
    ├── aiRules.md         # how the AI assistant works with the user
    ├── log.md             # how these documents were decided, and every later change
    ├── PhaseB_Individual_Coding.ipynb   # copy of the provided notebook; the whole implementation
    ├── nomsCatalunya.txt                # copy of the dataset, next to the notebook (it loads it from the current directory)
    └── results/                         # created by the notebook: one .npz per training run (cache)
```

All the code lives in the notebook. There are no `.py` modules.

## 2. Libraries

| Library | Used for |
| --- | --- |
| `numpy` (`np`) | Arrays, the sampling generator (`np.random.default_rng`), the cache (`np.savez`, `np.load`) |
| `autograd` | Differentiation of the loss, inside the provided `train` (not called directly) |
| `matplotlib.pyplot` | The loss-curve plot |
| `time`, `os`, `zlib` | Timing; the `results/` folder; a stable checksum of the names a run trained on (`zlib.crc32`) |

Everything runs eagerly on a CPU. There is no JIT: a run is plain Python looping over steps.

## 3. Notebook structure

| Part | Content | Names defined |
| --- | --- | --- |
| Provided cells | `load_dataset`, `initialize_parameters`, `make_forward_loss`, `train`, `generate`, `sample_names`; sanity-check run | unchanged |
| Track 2 — setup | Configuration · data · parameter counts | `CONFIG`, `docs`, …, `n_parameters` |
| Track 2 — runs | Run and cache functions · the three runs · loss curves | `run_experiment`, `run_cached`, `RUNS`, `RESULTS`, `plot_losses` |
| Track 2 — comparison | Table · samples | `print_table` |
| Track 2 — write-up | Notes under the notebook's write-up cell | — |
| Final question | Notes under "Adapting microGPT to a new problem" | — |
| Final checks | The six checks of FR12 | — |

The Track 2 stub cell (`values = [...]`) is replaced by the cells above; the notebook's own Track 2 Markdown and write-up cell stay in place. The cells of the other tracks are left as provided.

## 4. Components

### 4.0 Configuration and seed — FR1

The first cell of the track starts with `import os, zlib, time` and defines:

```python
CONFIG = {
    "seed": 112358,                 # passed to load_dataset, train and default_rng
    "depths": [1, 3, 6],            # the ablated hyperparameter: n_layer
    "n_embd": 128, "n_head": 8, "block_size": 128,   # fixed: train's defaults
    "steps": 3000,                  # Phase B training length
    "n_samples": 100,               # names generated per run (used for the table's measures)
    "n_print": 10,                  # of those, the ones printed (the notebook's Track 2 asks for 10)
    "smooth_window": 100,           # steps in the moving average and in the "final loss"
    "use_cache": True,
}
```

The learning rate (0.001, decaying linearly to 0 over `num_steps`), `beta1`, `beta2`, `adam_eps` and the sampling temperature (0.5) are the provided functions' defaults and are **not** copied into `CONFIG`: the runs leave them untouched, so there is one source for each value. The provided sanity-check cell uses `seed=42`; it is not edited.

Run names: `layers<n>_s<seed>`, for example `layers1_s112358`, `layers3_s112358`, `layers6_s112358`.

### 4.1 Data — FR2

`docs, uchars, char_to_id, id_to_char, BOS, vocab_size = load_dataset(seed=CONFIG["seed"])`. The function reads `nomsCatalunya.txt` from the current directory, strips and lower-cases each line, shuffles the list with `random.shuffle` after `random.seed(seed)`, builds the 64-character vocabulary, and sets `BOS = 64`, `vocab_size = 65`. The first cell prints the counts of FR2 and the first three names. Training step `s` uses `docs[s % len(docs)]`; with 3,000 steps and about 297 thousand names the walk never wraps, so a run never visits the same position twice.

### 4.2 Parameter counts — FR3

`train` already takes `n_layer`, `n_embd`, `block_size` and `n_head` as arguments, and creates the weights of layer `i` in a loop (`initialize_parameters`), so the depth needs no change to the provided code. `head_dim = n_embd // n_head = 16` is derived inside `train`.

`n_parameters(params)` = `sum(v.size for v in params.values())`.

**Parameter count**, from the provided `initialize_parameters`:

| Part | Name | Shape | Parameters |
| --- | --- | --- | --- |
| Token embeddings | `wte` | 65 × 128 | 8,320 |
| Positional embeddings | `wpe` | 128 × 128 | 16,384 |
| Output matrix | `lm_head` | 65 × 128 | 8,320 |
| **Outside the blocks** | | | **33,024** |
| Per layer: attention | `layer<i>.attn_wq`, `attn_wk`, `attn_wv`, `attn_wo` | 4 × (128 × 128) | 65,536 |
| Per layer: MLP | `layer<i>.mlp_fc1` (512 × 128), `mlp_fc2` (128 × 512) | 2 × 65,536 | 131,072 |
| **Per layer** | 6 matrices | | **196,608** |

`parameters(n_layer) = 33,024 + 196,608 · n_layer`: 229,632 for one layer, 622,848 for three (the number the assignment states), 1,212,672 for six. There are no biases. The check cell initializes the parameters of each depth with `np.random.default_rng(CONFIG["seed"])` and the provided `initialize_parameters(rng, vocab_size, 128, 128, n_layer)`, prints the count, and asserts the formula and the layer names.

### 4.3 Training equals generation — FR4 (assistant check)

In the provided code the training pass (`make_forward_loss`) returns the loss and `generate` returns a sampled name, so neither returns logits. The assistant therefore verifies FR4 in a temporary cell that copies the two loops with a `return logits`: for each depth, initialize with the base seed, take one short name (`BOS` plus a few characters), compute the logits at the last position with the full-sequence pass and with the token-by-token KV-cache pass, and print `max │difference│` (expected to be rounding-level). The temporary cell is deleted before the task closes and the numbers go to `log.md`.

### 4.4 Runs and cache — FR5, FR6

- `run_experiment(name, n_layer, config)` → dict. It calls the provided
  `train(docs, char_to_id, BOS, vocab_size, n_layer=n_layer, n_embd=config["n_embd"], block_size=config["block_size"], n_head=config["n_head"], num_steps=config["steps"], seed=config["seed"], verbose=False)` → `(params, hp, loss_history)`, timing the call with `time.time()`. Then, with a fresh `rng = np.random.default_rng(config["seed"])`, it calls `sample_names(params, hp, id_to_char, BOS, vocab_size, rng, n=config["n_samples"])`.
  - Stored: `n_layer`; `losses` (3,000,) from `loss_history`; `time` (s); `n_params` (`n_parameters(params)`); `samples` (100 strings); `data_crc`, the `zlib.crc32` of `"\n".join(docs[:steps])`; and the settings the run used (`seed`, `n_embd`, `n_head`, `block_size`, `steps`, `n_samples`, `temperature`, the temperature being `sample_names`'s default, read with `inspect.signature` rather than typed again). The trained weights are not stored.
- `run_cached(name, n_layer, config)` → the same dict, loaded from `results/<name>.npz` if it exists and `CONFIG["use_cache"]`, otherwise computed and saved. It records `RUNS[name] = {"n_layer": n_layer, "seed": config["seed"]}` and prints one line: `<name>: computed` or `<name>: loaded from cache`.
- The three runs: `RESULTS = {n: run_cached(f"layers{n}_s{CONFIG['seed']}", n, CONFIG) for n in CONFIG["depths"]}`. Output: three lines.

Training correctness is verified by the assistant with a temporary cell (3 steps of the one-layer model: three finite losses, one recorded per step, the stored settings present) and a second call that loads identical arrays; both are deleted before the task closes.

### 4.5 Loss curves — FR7

`plot_losses(results, window)`: for each depth, the per-step loss as a thin translucent line and its moving average (`np.convolve` with a window of 100, `mode="valid"`, plotted from step `window`) as a thick line of the same colour; x axis "training step", y axis "training loss (nats)", legend `n_layer = …`, grid. After the plot, one printed line per run: `n_layer, first-step loss → mean of the last 100 steps, parameters`.

Each step's loss is computed by `train` on one name, **before** that step updates the weights, and the walk through the file never revisits a name within 3,000 steps, so the training loss is already a held-out loss; no separate validation set is built.

### 4.6 Table and samples — FR8, FR9

`print_table(rows, columns)` (rows: list of `(label, dict)`; columns: list of `(key, header, format)`) prints:

```
n_layer   Parameters   Final loss   Steps to ref. loss   Time (s)   Mean length   Already in file (%)   Distinct
   …           …            …               …                …            …                 …                …
```

- **Final loss:** the mean of the last 100 stored step losses (the assignment's "smoothed loss").
- **Steps to ref. loss:** the first step at which the 100-step moving average of a run is at or below the **reference loss**, the highest of the three final losses (so every run reaches it). It answers "which value trained fastest to a given loss" for a given loss that all three reach.
- **Mean length:** the average number of characters of the 100 samples.
- **Already in file (%):** the share of the 100 samples that appear among the names of the file (after lower-casing; the file has 208,252 distinct names, held in a Python `set` built once). A sample in the set was reproduced from the data; one not in it is new. It is the measure of memorizing that the write-up's third question asks about, and it needs no judgement on whether a name "sounds Catalan", which no number can give.
- **Distinct:** how many different strings there are among the 100 samples.

The "Reading" lines (FR8) are built from the table's values, for example `"parameters grow ×5.3 from 1 to 6 layers; the final loss changes ×…; training time ×…"`. Under the table, the first 10 samples of each depth are printed in order, in three blocks headed `n_layer = …`, with the sampling seed and temperature printed once above them.

### 4.7 Notes — FR10, FR11

Two Markdown cells with bullet notes, placed directly under the notebook's write-up cell (Track 2) and under the final question, each citing numbers by where they come from ("the table", "the plot", "the samples"). They contain no code and no finished paragraphs.

- **Write-up notes:** grouped under the notebook's three questions (fastest to a given loss; better names or only a lower loss number; signs of memorizing at the largest depth), plus the cost, the limits of one seed and three values, and an idea for next time.
- **Final-question notes:** grouped under the seven numbered questions, with a sub-bullet for Task A and another for Task B each. In outline:
  - *Data:* A needs a province label per name; B needs the same labels, with names split between training and test by name.
  - *Input and target:* A conditions the next-character prediction on a province (an embedding added into the residual stream or a province token before the name); B maps the whole name to one of four classes.
  - *What stays and what changes (`training.jpg`):* embeddings, residual stream, attention and MLP blocks stay; for A the input embedding changes, for B the output head changes from 65 characters to 4 classes and is read from one position.
  - *Loss:* A, the same next-character cross-entropy; B, cross-entropy against the province.
  - *Mask, KV cache and sampling:* A keeps all three; B needs sampling and the KV cache no more, and the causal mask can stay (the last position sees everything) or go.
  - *Using the model:* A, start from the province token and sample until `BOS`; B, encode the name and take the largest of the four scores.
  - *Checking:* A, do the names look like those of the requested province, and are they new; B, accuracy on held-out names.

  The box numbers of `training.jpg` are taken from the infographic and the tutorial when the task is done, not from this outline.

### 4.8 Final checks — FR12

One code cell at the end of the track. It reads every run in `RUNS` from `results/`, runs the six checks with `assert`, and prints:

```
✓ 1. Only the number of layers differs between the three runs
✓ 2. Same seed, same names in the same order in every run
✓ 3. Parameter counts match 33,024 + 196,608 × layers
✓ 4. 3,000 steps never wrap around the file: every training loss is on unseen names
✓ 5. Samples drawn with the same seed and settings in every run
✓ 6. Every run is complete: 3,000 finite losses, samples only with known characters
All 6 checks passed.
```

Check 1 compares the stored settings run by run and allows a difference only in `n_layer` (and in what follows from it: `n_params`). Check 2 compares the three `data_crc` values and the stored `seed`. Check 4 asserts `steps ≤ len(docs)`. Check 6 asserts `len(losses) == steps`, `np.isfinite(losses).all()` and that every character of every sample is in `uchars`.

## 5. Data flow

```
nomsCatalunya.txt ─► load_dataset(seed 112358): strip, lower-case, shuffle ─► docs (297,292 names), vocabulary of 65
   │ step s uses docs[s % len(docs)]  (s = 0 … 2,999: the same names, in the same order, in every run)
   ▼
for n_layer in [1, 3, 6]:
   train(docs, …, n_layer=n, num_steps=3000, seed=112358) ─► params, hp, loss_history (3,000,)
   sample_names(…, rng(112358), n=100) ─► samples (100,)
   ─► results/layers<n>_s112358.npz   (losses, time, n_params, samples, settings, data_crc)
all runs ─► plot (curves) · table (loss, size, time, samples) · samples printed · six checks
```

## 6. Design decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Ablated hyperparameter | `n_layer` | Depth changes the number of parameters in a simple, exact way (196,608 per layer); `n_head` leaves the count unchanged at fixed `n_embd`, and `n_embd` changes every shape at once. One hyperparameter with a clean formula makes the comparison and its checks easy to state. The notebook itself suggests `[1, 3, 6]` for it. |
| Values | 1, 3, 6 | 3 is the baseline, so the experiment is centred on a model the assignment already describes; 1 is the smallest depth; 6 doubles the baseline. Two outside values suffice to see a direction without making the slowest run too long. |
| Number of runs | Three, the middle one at the baseline | The track asks for three runs; training the baseline again under the same code path keeps the three runs strictly comparable instead of mixing in the sanity-check run (which uses seed 42). |
| Seed | The same in every run, 112358 | The assignment asks for a fixed seed and comparable settings. The same seed shuffles the names identically, so every depth trains on the same names at the same steps; the initial weights differ only because their shapes do. |
| Provided cells | Not edited | The notebook says the baseline cell should not need modifying; the track calls its functions. Track 2 reloads the dataset with its own seed instead of changing the sanity-check cell. |
| Training and validation loss | The per-step training loss only | Each loss is measured on a name not yet trained on, so it is already held-out; a validation set would add machinery without adding information. |
| Final loss | Mean of the last 100 steps | The single-name loss is noisy; the assignment's smoothed loss uses the same window. |
| "Fastest to a given loss" | Steps for the moving average to reach the highest of the three final losses | The notebook's write-up asks it; this reference loss exists for every run and needs no hand-picked threshold. |
| What is stored | Losses, time, count, samples, settings, data checksum; not the weights | The comparison needs nothing else, and the cache stays tiny. Samples are drawn right after training, while the weights exist. |
| Samples | 100 generated, first 10 printed, same generator seed for every depth, no hand selection | The notebook asks for 10 names per value; the extra 90 make the "already in file" share and the mean length meaningful. Sequential draws from the same generator mean the first 10 are the 10 a shorter run would give. |
| Memorizing | Share of samples found in the file | An objective, cheap measure for the write-up's overfitting question; the quality of a name stays for the write-up to discuss with examples. |
| Equivalence of training and generation | Verified by the assistant, not left in the notebook | The provided functions do not return logits, so a permanent check would copy the model's loops into the notebook. |
| Notes, not text | Bullet notes under the write-up and the final question | Both are graded as the user's own analysis. |

## 7. How to run

Open `practical3/PhaseB_Individual_Coding.ipynb` with `nomsCatalunya.txt` in the same folder and choose **Restart kernel and run all** (the provided sanity-check cell runs first). For a fully reproducible run, delete `results/` first; with it filled, the Track 2 cells finish without retraining.
