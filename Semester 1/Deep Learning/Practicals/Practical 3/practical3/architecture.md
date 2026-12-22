# Architecture — Practical 3, Phase B, Track 2

All the code lives in the notebook; `nomsCatalunya.txt` is in the same folder. The Track 2 stub cell (`values = [...]`) is replaced by the nine Markdown + code pairs below, in this order. The provided functions are called, never edited.

## 1. Setup

**1. `### Setup: configuration`.** Markdown: what `n_layer` is (each block adds its correction to the residual stream), and why only `depths` has several values. Code: print every setting.

```python
import time

CONFIG = {
    "seed": 42,                 # passed to load_dataset, train and default_rng
    "depths": [1, 3, 6],        # the ablated hyperparameter: n_layer
    "n_embd": 128, "n_head": 8, "block_size": 128,   # fixed: train's defaults
    "steps": 3000,              # one name per step
    "n_samples": 100,           # names generated per run (used for the table's measures)
    "n_print": 10,              # of those, the ones printed
    "smooth_window": 100,       # steps in the moving average and in the "final loss"
    "loss_levels": [2.2, 2.0, 1.8],   # losses of the "steps to reach" table
}
```

The learning rate, Adam constants and temperature are the provided functions' defaults and are not copied here.

**2. `### Setup: data`.** Markdown: characters to integers, `BOS` at both ends, the seed fixes which name each step sees, no line is used twice but some names repeat. Code: `docs, uchars, char_to_id, id_to_char, BOS, vocab_size = load_dataset(seed=CONFIG["seed"])`; `train_docs = docs[:CONFIG["steps"]]`; print the counts of FR2.

**3. `### Setup: parameter counts`.** `n_parameters(params)` → int, the sum of the array sizes. For each depth, call `initialize_parameters(np.random.default_rng(seed), vocab_size, n_embd, block_size, n_layer)` and print depth, parameters and number of per-layer matrices. Markdown: the table below, and why depth needs no change to the provided code (each layer takes and returns 128 numbers). What is cut into 8 heads of 16 is the queries, keys and values, not the matrices.

| Part | Matrices | Parameters |
| --- | --- | --- |
| Outside the layers | `wte` 65 × 128, `wpe` 128 × 128, `lm_head` 65 × 128 | 33,024 |
| Per layer, attention | `attn_wq`, `attn_wk`, `attn_wv`, `attn_wo`, each 128 × 128 | 65,536 |
| Per layer, MLP | `mlp_fc1` 512 × 128, `mlp_fc2` 128 × 512 | 131,072 |

## 2. Runs

**4. `### Runs: one training run`.** `run_experiment(n_layer, config)` → dict. No output. Markdown: why only `n_layer` changes; the three uses of the seed (shuffle, initial weights, sampling); why each loss is held-out (measured before the update, on a line not used before).

1. Time only the call `train(docs, char_to_id, BOS, vocab_size, n_layer=…, n_embd=…, block_size=…, n_head=…, num_steps=…, seed=…, verbose=False)`.
2. Generate with a **fresh** generator: `sample_names(params, hp, id_to_char, BOS, vocab_size, np.random.default_rng(seed), n=n_samples)`.
3. Return `seed`, `n_samples`, `temperature` (`sample_names.__defaults__[-1]`), `losses` (array), `time` (s), `n_params` and `samples` (list). Weights are not kept.

**5. `### Runs: the three depths`.** Fill `RESULTS[n_layer]` in a loop over the depths and print `n_layer = …: trained`. Results stay in memory. Markdown: the baseline is trained again so that the three models share the same code and timing.

**6. `### Runs: loss curves`.** Markdown: why the raw curve jumps and what the thick line is.

- `moving_average(losses, window)` = `np.convolve(losses, np.ones(window) / window, mode="valid")`, shape `(steps − window + 1,)`. The first value belongs to step `window`; the last one **is** the final loss, everywhere in the notebook.
- `plot_losses(results, window)`: one 10 × 5 figure; per-step loss thin (`alpha=0.15`, width 0.6) and moving average thick (width 2, `zorder=3`), same colour per depth: `#2a78d6`, `#eb6834`, `#4a3aa7`. Axis labels "training step" and "training loss (nats)", title, legend, light grid.
- Below the plot, one line per run: `n_layer = …: loss … at the first step → … (mean of the last 100 steps), … parameters`.

## 3. Comparison

**7. `### Comparison: table`.** Markdown: what each column means, and that a lower loss does not mean better names.

- `print_table(rows, columns)`: rows are `(label, dict)`, columns are `(key, header, format)`; aligned text, first column `n_layer`.
- `steps_to_reach(average, loss, window)`: first step at which the moving average is at or below `loss`: `argmax(average <= loss) + window`, after asserting that the loss is reached.
- **Reference loss:** the highest of the three final losses, so every run reaches it. Take it from `moving_average`, not `np.mean`: a rounding difference could make a run miss it. Print it above the table.

| Column | Value |
| --- | --- |
| Parameters, Final loss, Time (s) | from the run |
| Steps to ref. loss | `steps_to_reach` the reference loss |
| Mean length | average characters of the 100 samples |
| Already in file (%) | samples found anywhere in the file; not memorizing by itself |
| In training (%) | samples found in `train_docs`: the measure of memorizing |
| Distinct | different names among the 100 |

Below it, "Reading: from 1 to 6 layers" and three lines with the ratios of parameters, final loss and training time.

**8. `### Comparison: which depth is fastest to a given loss?`** One row per depth, one column per loss in `loss_levels` plus the reference loss; each cell is `step (seconds)`, with seconds = step × average time per step. Markdown: the reference loss is only reached near the end, so higher losses are added; they were chosen after seeing the curves; differences of a few steps mean little.

**9. `### Comparison: samples`.** Print the sampling seed and temperature once, then the first `n_print` samples under each `n_layer = …`. Markdown: not selected by hand; same temperature and random numbers for the three depths.

## 4. Decisions

| Decision | Reason |
| --- | --- |
| Ablate `n_layer` | It scales the parameters by an exact formula; `n_head` does not change the count. |
| Same seed everywhere | Every depth sees the same names at the same steps. |
| No validation set | Each training loss is already measured on an unseen name, except for a few repeats. |
| 100 samples, 10 printed | The assignment asks for 10; percentages need more. |
