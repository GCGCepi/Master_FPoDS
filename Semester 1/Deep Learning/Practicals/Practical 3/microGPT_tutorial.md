# microGPT from scratch — a tutorial

This tutorial explains microGPT from the ground up, one block of code at a time. It assumes you know what a transformer is (a neural network built around attention) but not how the pieces of one fit together.

microGPT is a GPT-style language model small enough to read in one sitting. It has 622,848 parameters, it is written in plain NumPy with `autograd` for the gradients, and it learns to invent Catalan place names, one character at a time. Every idea in it is the same idea that runs inside large language models; only the sizes are different.

Three infographics go with this tutorial, all in the same folder as this tutorial and the notebooks:

- `training.jpg`: one training step on the name `"laia"`, in numbered boxes 1–16.
- `attention.jpg`: attention step by step (boxes 6–11): the formula on one head, then the 8 heads.
- `generation.jpg`: one step of generating a new name (box 17).

Throughout the text, **box *n*** refers to the numbered circles in those images. All the code shown is taken from `PhaseA_Understanding_microGPT.ipynb`.

---

## 1. The task: predict the next character

The training data, `nomsCatalunya.txt`, has 297,292 Catalan place names, one per line: `almacelles`, `abocador de can planes`, `barcelona`, … (everything is lower-cased).

microGPT learns one thing: **given the characters so far, predict the next one.** That single skill is enough to write new names: give it a start signal, let it predict a first character, pick one, feed it back in, predict the next, and so on, until it predicts "end of name".

So the same trained model is used in two ways:

- **Training** shows the model a whole real name **at once** and checks all of its next-character predictions against the truth. The parameters are then nudged to make the truth more likely.
- **Generation** has no name to look at. It builds one, one character per step, feeding each new character back in.

The two use exactly the same weights, but the code for each looks quite different. Sections 2–9 follow training; section 10 covers generation.

## 2. The map

![One training step on "laia", block by block](training.jpg)

Read the training infographic from top to bottom:

- **Top row (boxes 1, 4, 5):** the name becomes numbers, then vectors. In box 5, the sum of the two embeddings is labelled `= x`: that is where the blue band starts.
- **Blue band:** the *residual stream*, the main vector each position carries through the model (section 4).
- **Dashed frame (box 13):** the transformer block, repeated 3 times. Inside it, attention (boxes 6–11) and an MLP (box 12) each *read* from the band and *add* their result back. Attention is expanded in `attention.jpg` (section 6).
- **Bottom row (boxes 14–16):** turning the final vectors into predictions, measuring the error, and updating the weights.
- **Left (boxes 2, 3):** the parameters, and three small helper functions used everywhere.
- **Top right (box 17):** a pointer to the second infographic, `generation.jpg` (section 10).

The shapes in blue are the output of each box, for `"laia"`. You do not need to memorise them: by the end of this tutorial you should be able to explain every one.

## 3. From text to numbers

### Tokenizer (box 1)

A neural network works with numbers, not letters. microGPT uses the simplest possible tokenizer: **every character is a token.** The notebook collects every distinct character in the dataset (letters, accented letters, digits, spaces, apostrophes…) and gives each one an integer id from 0 to 63. One extra id, 64, is reserved for a special token called **`BOS`** ("beginning of sequence"), which marks both the start and the end of a name. That makes a vocabulary of **65** tokens.

```python
tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
```

For `"laia"`:

```
"laia"  ->  [64, 31, 20, 28, 20, 64]      i.e.  BOS l a i a BOS
```

Large models use *subword* tokenizers with tens of thousands of tokens (pieces of words). Characters keep everything tiny and easy to inspect, at the price of longer sequences.

### Inputs and targets (box 4)

The model must predict, at every position, the token that comes next. So the sequence is shifted by one:

```python
T = len(tokens) - 1
input_ids = tokens[:T]     # BOS l a i a
target_ids = tokens[1:]    # l a i a BOS
```

| position | 0     | 1   | 2   | 3   | 4     |
| -------- | ----- | --- | --- | --- | ----- |
| input    | `BOS` | `l` | `a` | `i` | `a`   |
| target   | `l`   | `a` | `i` | `a` | `BOS` |

One name of 4 characters gives **`T = 5` predictions**, all made in a single pass. The last one teaches the model when to stop: after `l a i a`, the right answer is `BOS`, "end of name".

## 4. Embeddings and the residual stream

### Embeddings (box 5)

An id like 31 is just a label: 31 is not "bigger" than 20 in any meaningful way. So each id is turned into a **vector of 128 numbers, its embedding**, by looking up one row of a table:

```python
x = sd["wte"][input_ids] + sd["wpe"][np.arange(T)]
```

- **`wte`** (token embeddings) has shape `(65, 128)`: one row per token in the vocabulary. Indexing it with the 5 input ids picks 5 rows, so the result is `(5, 128)`. These rows start random and are *learned*: during training, characters that behave similarly end up with similar vectors. It is the same idea as a word embedding, but for characters.
- **`wpe`** (positional embeddings) has shape `(128, 128)`: one row per position, 0 to 127. Attention, as we will see, has no built-in sense of order: it treats the positions it looks at as a set, so on its own it cannot tell `"laia"` from `"aial"`. (The causal mask gives only an indirect hint: each position sees a different number of earlier tokens.) Adding a vector that depends on the position gives the model that information directly.

The size of these vectors, 128, is the hyperparameter `n_embd`, the **embedding size**. It is the width of almost everything that follows.

**The sum is `x`, and this is where the residual stream starts** (the `= x` line in box 5). The code then normalises it once (`x = rmsnorm(x)`, section 5) before the first block; the infographics leave that step out to keep the picture simple.

### The residual stream (the blue band)

From here on, each position carries one vector of 128 numbers, `x`. This is the **residual stream**. Everything else in the model is organised around it:

1. A sub-block (attention or MLP) **reads** a normalised copy of `x`.
2. It **computes** something from it.
3. It **adds** its result back to `x`.

```python
residual = x
x = rmsnorm(x)          # read a normalised copy
...                     # compute
x = ... + residual      # add the result back
```

`x` is never replaced, only added to. That is why its shape stays `(5, 128)` from the embedding (box 5) all the way to the LM head (box 14), and why every sub-block must output exactly 128 numbers per position: otherwise its result could not be added back.

A good mental picture is a **shared workspace**. The embeddings write "which character, at which position". Attention writes information gathered from other positions. The MLP writes a transformation of each position on its own. The LM head reads the final result. And because each block only adds a correction, gradients can flow straight back through the additions during training, which is what makes deep stacks trainable.

## 5. Two helpers (box 3)

```python
def rmsnorm(x):
    return x / anp.sqrt(anp.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)
```

**RMSNorm** rescales each vector so that its root-mean-square is 1. Without it, adding sub-block after sub-block to the residual stream would let the numbers grow or shrink uncontrollably. Inside the blocks, microGPT applies it *before* each sub-block ("pre-norm"), to the copy the sub-block reads, never to the stream itself. The only exception is the very start: `x` is normalised once, right after the embeddings. RMSNorm has no learned parameters here.

**Softmax** turns a vector of arbitrary scores into probabilities (positive, summing to 1): `exp(score)` divided by the sum of all the `exp`s. **Log-softmax** is its logarithm, computed in a numerically stable way, used for the loss.

All three work along the last axis and keep the shape of their input.

## 6. Causal self-attention (boxes 6–11)

Attention is the only place where positions exchange information. Everything else in the model treats each position on its own.

The question attention answers is: **to predict what comes after this position, which earlier positions should I look at, and what should I take from them?**

In formula form, this is the line you will find in almost every explanation of transformers:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √dₖ + M ) · V
```

`Q`, `K` and `V` hold the queries, keys and values of the positions (box 6), `dₖ = head_dim = 16` is their length, and `M` is the causal mask. Read it from the inside out:

- `Q·Kᵀ / √dₖ`: compare every query with every key (box 8);
- `+ M`: hide the future (box 8, the causal mask);
- `softmax(…)`: turn each row of scores into weights that sum to 1 (box 9);
- `· V`: take a weighted average of the values (box 10).

Many explanations write the formula without `M`: that is attention with no mask, as in the original transformer's encoder. For causal attention, the mask is added exactly there, before the softmax. microGPT computes this formula 8 times in parallel, once per head, on 16-number slices of `q`, `k` and `v` (box 7); then it glues the 8 results back together and mixes them with `attn_wo` (box 11).

The third infographic shows it with the matrices drawn to scale: panel 1 is the formula for one head on `"laia"`, and panel 2 shows the 8 heads side by side. The rest of this section takes the formula apart, one box at a time.

![Attention step by step: the formula on one head of "laia", then the 8 heads](attention.jpg)

### Queries, keys and values (box 6)

From its (normalised) vector, each position computes three new vectors, each a linear projection by a learned `(128, 128)` matrix:

```python
Q = x @ sd[f"layer{li}.attn_wq"].T
K = x @ sd[f"layer{li}.attn_wk"].T
V = x @ sd[f"layer{li}.attn_wv"].T
```

- **Query (`q`)**: what this position is looking for.
- **Key (`k`)**: what this position offers, to be matched against queries.
- **Value (`v`)**: what this position passes on if it is chosen.

`(5, 128) @ (128, 128)ᵀ` gives `(5, 128)` for each of the three.

> **Python note: `@` and `.T`.** With NumPy arrays, `a @ b` is **matrix multiplication** (element-by-element multiplication is `a * b`, a different thing). The inner sizes must match and the result takes the outer ones: `(5, 128) @ (128, 512)` gives `(5, 512)`. `W.T` is the **transpose** of `W`: rows become columns. microGPT stores every weight matrix as `(output size, input size)`, so it writes `x @ W.T`; for example, with `mlp_fc1` of shape `(512, 128)`, `x @ mlp_fc1.T` is `(5, 128) @ (128, 512)` → `(5, 512)`. In `generate`, where `x` is a single vector `(128,)`, the code writes `W @ x` instead, which gives the same numbers. `anp.matmul(a, b)` is the same operation as `a @ b`; with 3-D arrays such as `(8, 5, 16)` it does one matrix multiplication per head.

**What does "projection" mean?** A projection is the simplest thing a neural network does to a vector: multiply it by a matrix of learned weights. You will also see it called a *linear layer*. If `W` has shape `(128, 128)`, then `x @ W.T` produces 128 new numbers, and each of them is a weighted sum of all 128 numbers of `x`, with the weights taken from one row of `W`:

```
new[j] = W[j, 0]·x[0] + W[j, 1]·x[1] + … + W[j, 127]·x[127]
```

A tiny example, with 3 numbers in and 2 out:

```
x = [1, 2, 3]

W = [[1, 0, 0],      row 0: keep x[0]
     [0, 1, 1]]      row 1: add x[1] and x[2]

x @ W.T = [1·1 + 0·2 + 0·3,  0·1 + 1·2 + 1·3] = [1, 5]
```

Each row of `W` is a direction to look along, and each output number measures how much of `x` lies along that direction: `x` is *projected* onto 128 learned directions, hence the name. (Mathematicians reserve "projection" for a special kind of matrix; in deep learning it simply means a learned linear map.)

Why three projections of the same vector? Because `attn_wq`, `attn_wk` and `attn_wv` are three different matrices, they give three different views of the same position: one tuned to express what it is looking for (the query), one what it offers (the key), and one what it passes on (the value). Nobody designs these views: training finds the matrices that make them useful. The output does not have to be the same size as the input either: `mlp_fc1` projects 128 numbers up to 512 (section 7), and `lm_head` projects 128 numbers down to 65 logits (section 9). The output projection `attn_wo` (box 11) is the same operation once more.

### Several heads (box 7)

```python
Q = anp.transpose(Q.reshape(T, n_head, head_dim), (1, 0, 2))
```

The query, key and value vectors, 128 numbers each, are cut into **8 slices of 16 numbers**, one per *head* (panel 2 of `attention.jpg`). Head 0 uses numbers 0–15 of `q`, `k` and `v`; head 1 uses 16–31; and so on. The `reshape` gives `(5, 8, 16)`, and the `transpose` puts the head first, `(8, 5, 16)`, so the 8 heads can be processed side by side.

**Careful: what is cut is `q`, `k` and `v`, not `x`.** A head does *not* see only one eighth of the residual stream. Each of the 16 numbers in head 0's query was computed from all 128 numbers of `x`, using one row of `attn_wq`:

```
q of head h  =  x @ attn_wq[16h : 16h+16, :].T      →  16 numbers, built from all of x
```

So rows 0–15 of `attn_wq` are head 0's own projection, rows 16–31 are head 1's, and so on (the same holds for `attn_wk` and `attn_wv`). One big `(128, 128)` multiplication followed by a cut is just a faster way of doing 8 separate projections of size `(16, 128)`, one per head.

The split itself computes nothing and adds no weights: it only regroups numbers that were already computed. What matters is what comes next: each head computes its *own* attention pattern from its own 16-number queries and keys. With one head, a position could only take one weighted average of the others. With 8, it can look at 8 places for 8 different reasons: one head might learn to look at the previous character, another at the start of the name. What each head does is learned, not programmed. And it costs almost nothing: the parameters and the multiplications are the same as for one big head of 128 numbers (8 × 16 = 128); the only extra work is computing 8 small softmaxes instead of one.

### Scores (box 8)

```python
scores = anp.matmul(Q, anp.transpose(K, (0, 2, 1))) / (head_dim ** 0.5)
```

For each head, every query is compared with every key by a dot product: a large value means "this key matches what I am looking for". Per head, `(5, 16) @ (16, 5)` gives a `(5, 5)` table, and with 8 heads, `(8, 5, 5)`. Row *i* of each table says how much position *i* is interested in each position *j*.

The division by `√head_dim = √16 = 4` keeps the scores in a sensible range: a dot product of 16 numbers grows with the number of terms, and very large scores would make the softmax that follows put all its weight on one position.

### The causal mask (box 8, continued)

In training, the whole name is processed at once. That creates a problem: the position holding `l` (position 1) has to predict `a`, and `a` is right there at position 2. If it could look ahead, it would simply copy the answer. So the future is hidden:

```python
causal_mask = np.triu(np.full((T, T), -1e10), k=1)
scores = scores + causal_mask[np.newaxis]
```

For `"laia"` the mask looks like this (`0` = allowed, `–` = −10¹⁰):

```
                keys:  BOS  l    a    i    a
query BOS (→ l)        0    –    –    –    –
query l   (→ a)        0    0    –    –    –
query a   (→ i)        0    0    0    –    –
query i   (→ a)        0    0    0    0    –
query a   (→ BOS)      0    0    0    0    0
```

Every position may look at itself and at earlier positions, never later ones. The same `(5, 5)` mask is added to all 8 heads. This is what makes it fair to train all 5 predictions in one pass, and it is why this kind of attention is called **causal**.

### Weights (box 9)

```python
weights = softmax(scores)
```

Softmax turns each row of scores into **attention weights**: positive numbers that sum to 1. Masked positions had a score of −10¹⁰, so their weight is exactly 0. Shape: still `(8, 5, 5)`.

### Weighted sum and merging the heads (box 10)

```python
out = anp.matmul(weights, V)
out = anp.transpose(out, (1, 0, 2)).reshape(T, n_embd)
```

Each position now takes a **weighted average of the values** of the positions it attends to: `(8, 5, 5) @ (8, 5, 16)` gives `(8, 5, 16)`, 16 numbers per head and position. The 8 heads are then put side by side again: transpose to `(5, 8, 16)`, reshape to `(5, 128)`.

### Output projection and the residual add (box 11)

```python
x = out @ sd[f"layer{li}.attn_wo"].T + residual
```

A last `(128, 128)` matrix mixes the heads' results together, and the result is **added to the residual stream**. Shape: `(5, 128)`, as always.

## 7. The MLP (box 12)

```python
residual = x
x = rmsnorm(x)
x = anp.maximum(0, x @ sd[f"layer{li}.mlp_fc1"].T)
x = x @ sd[f"layer{li}.mlp_fc2"].T + residual
```

After attention, each position goes through a small two-layer network on its own: widen from 128 to 512 numbers (`mlp_fc1`, `(512, 128)`), apply ReLU (negative values become 0), and narrow back to 128 (`mlp_fc2`, `(128, 512)`). The result is added to the residual stream.

A useful way to remember the division of labour: **attention moves information between positions; the MLP transforms information within a position.** Most of the model's parameters, and much of its "knowledge" about which character combinations make sense, live in the MLPs.

## 8. Stacking the blocks (box 13)

Attention plus MLP make one **transformer block**. microGPT stacks 3 of them (`n_layer = 3`):

```python
for li in range(n_layer):
    ...   # attention, then MLP, with the weights of layer li
```

The code is the same for every layer, but each layer has its own weights (`layer0.attn_wq`, `layer1.attn_wq`, …). Because each block takes `(5, 128)` and returns `(5, 128)`, blocks can be chained as many times as we like. Each block adds a little more to the residual stream, and can build on what the blocks before it wrote.

## 9. Predictions, loss and learning

### LM head and loss (box 14)

After the last block, each position's vector must become a prediction over the 65 possible next tokens:

```python
logits = x @ sd["lm_head"].T
lp = log_softmax(logits)
loss = -anp.mean(lp[np.arange(T), target_ids])
```

- `lm_head`, shape `(65, 128)`, turns each 128-vector into **65 scores, the logits**: `(5, 65)`.
- `log_softmax` turns them into log-probabilities, still `(5, 65)`.
- For each position, we keep the log-probability the model gave to the **true** next token (`target_ids`): `(5,)`.
- The **loss** is minus their average, one number. This is the **cross-entropy**: it is 0 if the model gives probability 1 to every right answer, and it grows as the right answers become less likely.

A model that knows nothing gives every token probability 1/65, so it starts at a loss of about ln 65 ≈ 4.17.

### Gradients (box 15)

```python
loss_and_grad = value_and_grad(forward_loss)
loss_val, grads = loss_and_grad(params, tokens)
```

Nobody writes a backward pass by hand. `autograd` follows every operation in `forward_loss` and returns, together with the loss, its **gradient** with respect to every parameter: how much the loss would change if that number were nudged. Each gradient has the same shape as its parameter.

### Adam (box 16)

```python
m_buf[k] = beta1 * m_buf[k] + (1 - beta1) * g
v_buf[k] = beta2 * v_buf[k] + (1 - beta2) * g ** 2
...
params[k] -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
```

Adam moves every parameter a small step against its gradient. It keeps two running averages per parameter: of the gradient (`m`, a kind of momentum) and of the squared gradient (`v`, which sizes the step for each parameter separately). The learning rate starts at 0.001 and decreases linearly to 0 over training.

### The training loop

Each step takes the next name in the (shuffled) list, runs `forward_loss`, gets the gradients and applies Adam. The notebook runs 10,000 steps, one name per step. The file has 297,292 names, so a run uses only about 3% of them and never sees the same name twice: every loss value is measured on a name the model has never seen before.

The loss printed at each step is noisy, because it depends on which name was drawn; in one run of the notebook, the last step printed 2.49. Look at the trend, not at a single value.

### Where the parameters are (box 2)

| Parameter                                             | Shape                   | Numbers     |
| ----------------------------------------------------- | ----------------------- | ----------- |
| `wte` (token embeddings)                              | (65, 128)               | 8,320       |
| `wpe` (positional embeddings)                         | (128, 128)              | 16,384      |
| per layer: `attn_wq`, `attn_wk`, `attn_wv`, `attn_wo` | 4 × (128, 128)          | 65,536      |
| per layer: `mlp_fc1`, `mlp_fc2`                       | (512, 128) + (128, 512) | 131,072     |
| × 3 layers                                            |                         | 589,824     |
| `lm_head`                                             | (65, 128)               | 8,320       |
| **Total**                                             | 21 arrays               | **622,848** |

Two thirds of each layer's parameters are in the MLP. All of them start as random numbers (normal, standard deviation 0.08); everything the model knows comes from training.

## 10. Generation (box 17)

![One step of generation](generation.jpg)

To invent a name, the model runs one position at a time:

1. Start with `token_id = BOS`, position 0.
2. Look up its token and positional embeddings and add them: `x = wte[token_id] + wpe[pos]`, a single vector `(128,)` (the `= x` line in the Embedding box). Run it through the 3 blocks and get 65 logits.
3. Turn the logits into probabilities and **sample** a token from them.
4. If the sampled token is `BOS`, the name is finished. Otherwise, append its character, feed it back in at the next position, and repeat.

The infographic shows one pass of this loop at position 4: the tokens `BOS l a i` have already been processed, and the last `a` goes in now. Compared with training, three things are different.

### One token at a time

Only one token goes in, so the residual stream is a single vector, `(128,)`, instead of `(5, 128)`. Every block does the same computation as in training, on one row.

### The KV cache

The new token's query has to be compared with the keys of all earlier tokens, and their values mixed. Those keys and values were computed at earlier steps, and they never change, because earlier tokens cannot see later ones. So `generate` keeps them, layer by layer, in a **KV cache**, and only computes `q`, `k`, `v` for the new token:

```python
ks[li].append(k)
vs[li].append(v)
...
scores = np.einsum("hd,htd->ht", Q_h, K_h) / head_dim ** 0.5
```

At position 4 each layer's cache holds 5 rows: 4 from earlier steps and the one just appended. So `K` and `V` are `(5, 128)`, split into heads `(8, 5, 16)`, and the scores are `(8, 5)`: one query, 5 keys, per head. Without the cache, every step would recompute the keys and values of the whole prefix, again and again.

### No mask

There is no mask in generation, and none is needed: when a token is processed, the tokens after it do not exist yet. The cache only ever holds the past.

### Temperature

```python
probs = softmax_np(logits / temperature)
token_id = np.random.choice(vocab_size, p=probs)
```

Before the softmax, the logits are divided by the **temperature** (0.5 in the notebook). A temperature below 1 makes the likeliest characters even likelier: safer, more typical names. Above 1, the distribution flattens and the names become more surprising, and more often nonsense.

Here are some names the notebook generated after training:

```
la carreta    cal tomar     la campana    el porret     barranc de la font
camí de la collada    lo bassal    cal peret    camí de la la comona
```

Most follow real Catalan naming patterns (`cal …`, `camí de la …`, `barranc de …`), some may even exist, and a few show the model's limits (`de la la`).

### Same predictions either way

The mask in training and the cache in generation are two implementations of the same causal attention. If you feed `BOS l a i a` to generation one token at a time, the logits it computes at each step are the same, up to rounding error, as the ones the training pass computes for the same positions. Training learns exactly the function that generation uses.

## 11. microGPT and the original transformer

The transformer you may have seen first (based on Vaswani et al., 2017, *Attention Is All You Need*) was built for translation. It had an **encoder**, which reads the source sentence with unmasked attention, and a **decoder**, which writes the translation with causal attention and *cross-attention* to the encoder's output. GPT-style models, microGPT included, keep only the decoder side and drop cross-attention: one stack both reads the text so far and predicts what comes next. That is enough because, in language modelling, the input and the output are the same sequence.

|                  | Original transformer                          | microGPT                                 |
| ---------------- | --------------------------------------------- | ---------------------------------------- |
| Structure        | encoder (6 layers) + decoder (6 layers)       | decoder only, 3 blocks                   |
| Task             | translation                                   | next-character prediction                |
| Tokens           | ~37,000 subwords (BPE)                        | 64 characters + `BOS`                    |
| Width            | 512; 8 heads of 64; feed-forward 2,048        | 128; 8 heads of 16; MLP 512              |
| Positions        | fixed sinusoids                               | learned table `wpe`                      |
| Attention        | unmasked, causal and cross-attention          | causal only                              |
| Normalisation    | LayerNorm after each residual add (post-norm) | RMSNorm before each sub-block (pre-norm) |
| Biases           | yes                                           | none                                     |
| Output layer     | tied to the embeddings                        | separate `lm_head`                       |
| Regularisation   | dropout, label smoothing                      | none                                     |
| Producing output | beam search                                   | sampling with temperature                |
| Parameters       | ~65 million                                   | 622,848                                  |

So what replaces the "encoder output"? The closest thing is the residual stream after the last block: one vector per position, summarising that position and everything before it. Unlike an encoder's output, it only looks backwards, and nothing cross-attends to it: it goes straight into the LM head.

## 12. Summary

1. Characters become ids (box 1), shifted into inputs and targets (box 4).
2. Ids become 128-number **embeddings**, plus a positional embedding (box 5). Their sum starts the **residual stream**.
3. Three times (box 13): **attention** lets each position gather information from earlier positions (boxes 6–11), the **MLP** transforms each position on its own (box 12), and both add their results to the stream.
4. The **LM head** turns each final vector into 65 scores; the **loss** measures how unlikely the true next characters were (box 14).
5. **Autograd** computes the gradients and **Adam** updates the 622,848 parameters (boxes 15–16).
6. **Generation** runs the same blocks one token at a time, with a **KV cache** instead of a mask, and **samples** each next character (box 17).

## Glossary

- **`BOS`**: special token marking the start and the end of a name.
- **Embedding**: the learned vector of 128 numbers that represents a token (`wte`) or a position (`wpe`).
- **Residual stream**: the vector `x` each position carries through the model; sub-blocks read from it and add to it.
- **Projection** (or linear layer): multiplying a vector by a learned matrix; each output number is a weighted sum of all the input numbers.
- **Query, key, value**: the three projections attention uses to decide where to look (`q` against `k`) and what to take (`v`).
- **Attention**: `softmax(Q·Kᵀ / √dₖ + M) · V`: each position takes a weighted average of the values of the positions it may look at, weighted by how well its query matches their keys.
- **Head**: one of the 8 independent attention patterns, each with its own 16-number queries, keys and values (computed from all 128 numbers of `x`).
- **Causal mask**: in training, the matrix that stops each position from attending to later positions.
- **Logits**: the 65 raw scores for the next token, before the softmax.
- **Cross-entropy loss**: minus the average log-probability given to the true next tokens.
- **KV cache**: in generation, the stored keys and values of earlier tokens, so they are not recomputed.
- **Temperature**: the number the logits are divided by before sampling; lower is safer, higher is more random.

---

## What you will do next

This tutorial prepares you for the two phases of the practical.

- **Phase A — Understanding the code (in groups, not graded).** At the end of `PhaseA_Understanding_microGPT.ipynb` there are eight questions to discuss with your group and answer in text: why the model needs `BOS`, what the residual stream is for, why training needs a mask and generation does not, what the KV cache saves, where the model's knowledge is stored… The answers are not written as such in this tutorial: you will have to put together what you have read. The goal is simply that everybody in the group understands how the code works.
- **Phase B — Changing the code (individual).** In `PhaseB_Individual_Coding.ipynb` you will pick one coding track and run an experiment. At the end, everybody answers one more question in text: how you would adapt microGPT to a new problem, choosing between **conditional generation** (generate a place name from a given province) and **classification** (given a place name, say which province it belongs to). You will think about the data you would need, what goes into the model and what should come out, which boxes of `training.jpg` stay and which change, and whether the mask, the KV cache and sampling are still needed.

A hint for that last question: almost everything in sections 3–10 is a choice made for one particular task, predicting the next character. For your task, ask yourself which of those choices still make sense, and which do not.
