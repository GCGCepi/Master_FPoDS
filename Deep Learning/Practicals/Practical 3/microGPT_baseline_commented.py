"""
microGPT -- reusable NumPy+autograd baseline for Phase B experiments.

Same model as Phase A, refactored into functions so it is easy to retrain
with different hyperparameters, sampling strategies, etc.

Overview of the file:
    1. load_dataset          -> reads the names, builds the character vocabulary
    2. initialize_parameters -> creates all weight matrices (random normal)
    3. rmsnorm / softmax / log_softmax -> small math building blocks
    4. make_forward_loss     -> the transformer forward pass + cross-entropy loss
    5. train                 -> training loop with a hand-written Adam optimizer
    6. generate / sample_names -> autoregressive sampling using a KV cache
"""
import os
import random

import autograd.numpy as anp            # NumPy wrapper that autograd can differentiate through
from autograd import value_and_grad     # returns (function value, gradient w.r.t. 1st argument)
import numpy as np                      # plain NumPy, for constants / things without gradients
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def load_dataset(filename="nomsCatalunya.txt", seed=42):
    random.seed(seed)  # fixed seed -> the shuffle below is reproducible
    if not os.path.exists(filename):
        raise FileNotFoundError(f"{filename} not found in current directory")

    # One name per line; strip whitespace, lowercase, skip empty lines.
    with open(filename, encoding="utf-8") as f:
        docs = [line.strip().lower() for line in f if line.strip()]
    random.shuffle(docs)

    # Vocabulary = every distinct character that appears in the names.
    uchars = sorted(set("".join(docs)))
    # Special token BOS ("beginning/end of sequence"): gets the id after the last
    # character. It is used both to START a name and to mark where it ENDS.
    BOS = len(uchars)
    vocab_size = len(uchars) + 1

    char_to_id = {c: i for i, c in enumerate(uchars)}   # 'a' -> 0, 'b' -> 1, ...
    id_to_char = {i: c for i, c in enumerate(uchars)}   # inverse mapping
    return docs, uchars, char_to_id, id_to_char, BOS, vocab_size


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
def init_parameter(rng, shape, std=0.08):
    # Gaussian init with a small standard deviation, in float64.
    return (std * rng.standard_normal(shape)).astype(np.float64)


def initialize_parameters(rng, vocab_size, n_embd, block_size, n_layer):
    # All weights are stored in a flat dict {name: array}.
    # autograd accepts a dict of arrays as the differentiated argument, so `grads` later
    # comes back as a dict with the same keys and shapes as `params`.
    shapes = {
        "wte": (vocab_size, n_embd),       # token embedding table (one row per token)
        "wpe": (block_size, n_embd),       # positional embedding table (one row per position)
        "lm_head": (vocab_size, n_embd),   # output projection -> logits over the vocabulary
    }
    for i in range(n_layer):
        # Attention projections (queries, keys, values, output). Shape is (out, in),
        # which is why the forward pass later uses `x @ W.T`.
        shapes[f"layer{i}.attn_wq"] = (n_embd, n_embd)
        shapes[f"layer{i}.attn_wk"] = (n_embd, n_embd)
        shapes[f"layer{i}.attn_wv"] = (n_embd, n_embd)
        shapes[f"layer{i}.attn_wo"] = (n_embd, n_embd)
        # MLP: expand to 4*n_embd, then project back to n_embd.
        shapes[f"layer{i}.mlp_fc1"] = (4 * n_embd, n_embd)
        shapes[f"layer{i}.mlp_fc2"] = (n_embd, 4 * n_embd)

    return {name: init_parameter(rng, shape) for name, shape in shapes.items()}


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def rmsnorm(x, eps=1e-5):
    # RMS normalization: divide each vector (last axis) by its root-mean-square.
    # Unlike LayerNorm: no mean subtraction and no learned scale/bias.
    mean_square = anp.mean(anp.square(x), axis=-1, keepdims=True)
    return x / anp.sqrt(mean_square + eps)   # eps avoids division by zero


def softmax(x):
    # Subtracting the max doesn't change the result but prevents exp() overflow.
    x = x - anp.max(x, axis=-1, keepdims=True)
    ex = anp.exp(x)
    return ex / anp.sum(ex, axis=-1, keepdims=True)


def log_softmax(x):
    # log(softmax(x)) computed directly (more numerically stable than log of softmax).
    x = x - anp.max(x, axis=-1, keepdims=True)
    return x - anp.log(anp.sum(anp.exp(x), axis=-1, keepdims=True))


# --------------------------------------------------------------------------
# Forward pass + loss
# --------------------------------------------------------------------------
def make_forward_loss(n_layer, n_head, head_dim, n_embd):
    """Return a forward_loss function closed over the (static) architecture."""

    def forward_loss(params, tokens):
        # `tokens` is e.g. [BOS, a, b, c, BOS]. The model sees all but the last token
        # and must predict each NEXT token, so targets are the inputs shifted by one.
        T = tokens.shape[0] - 1             # number of positions to predict
        input_ids = tokens[:-1]
        target_ids = tokens[1:]

        # Embeddings: token embedding + position embedding, then normalize.
        positions = np.arange(T)
        x = params["wte"][input_ids] + params["wpe"][positions]    # shape (T, n_embd)
        x = rmsnorm(x)

        # Causal mask: -1e10 above the diagonal (k=1). After softmax those entries
        # become ~0, so position t can only attend to positions <= t (no peeking ahead).
        causal_mask = np.triu(np.full((T, T), -1e10), k=1)

        for li in range(n_layer):
            # ---------------- Self-attention block ----------------
            residual = x                    # saved for the skip connection
            xn = rmsnorm(x)                 # pre-norm: normalize before the sub-layer

            # Linear projections -> queries, keys, values, each (T, n_embd).
            q = xn @ params[f"layer{li}.attn_wq"].T
            k = xn @ params[f"layer{li}.attn_wk"].T
            v = xn @ params[f"layer{li}.attn_wv"].T

            # Split n_embd into n_head heads of size head_dim and move the head axis
            # first: (T, n_embd) -> (T, n_head, head_dim) -> (n_head, T, head_dim).
            q = anp.transpose(q.reshape(T, n_head, head_dim), (1, 0, 2))
            k = anp.transpose(k.reshape(T, n_head, head_dim), (1, 0, 2))
            v = anp.transpose(v.reshape(T, n_head, head_dim), (1, 0, 2))

            # Scaled dot-product attention, per head:
            # scores[h, i, j] = how much position i attends to position j.
            scores = anp.matmul(q, anp.transpose(k, (0, 2, 1))) / (head_dim ** 0.5)
            scores = scores + causal_mask[np.newaxis]   # broadcast mask over heads
            weights = softmax(scores)                   # each row sums to 1
            out = anp.matmul(weights, v)                # weighted sum of values

            # Merge heads back: (n_head, T, head_dim) -> (T, n_embd).
            out = anp.transpose(out, (1, 0, 2)).reshape(T, n_embd)

            # Output projection + residual connection.
            x = out @ params[f"layer{li}.attn_wo"].T + residual

            # ---------------- MLP block ----------------
            residual = x
            xn = rmsnorm(x)
            hidden = anp.maximum(0, xn @ params[f"layer{li}.mlp_fc1"].T)  # ReLU
            x = hidden @ params[f"layer{li}.mlp_fc2"].T + residual

        # Final projection to vocabulary logits, then cross-entropy loss:
        # average of -log P(correct next token) over all positions.
        logits = x @ params["lm_head"].T                  # (T, vocab_size)
        lp = log_softmax(logits)
        loss = -anp.mean(lp[np.arange(T), target_ids])    # pick log-prob of each target
        return loss

    return forward_loss


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(
    docs,
    char_to_id,
    BOS,
    vocab_size,
    n_layer=3,
    n_embd=128,
    block_size=128,        # max sequence length (also size of the positional table)
    n_head=8,
    num_steps=10_000,
    learning_rate=0.001,
    beta1=0.85,            # Adam: decay of the gradient moving average
    beta2=0.99,            # Adam: decay of the squared-gradient moving average
    adam_eps=1e-8,
    seed=42,
    verbose=True,
):
    """Train microGPT and return (params, hyperparams_dict, loss_history)."""
    head_dim = n_embd // n_head
    if n_embd % n_head != 0:
        raise ValueError("n_embd must be divisible by n_head")

    rng = np.random.default_rng(seed)    # seed controls the weight initialization
    params = initialize_parameters(rng, vocab_size, n_embd, block_size, n_layer)

    forward_loss = make_forward_loss(n_layer, n_head, head_dim, n_embd)
    # value_and_grad differentiates w.r.t. the FIRST argument (params) and
    # returns (loss, grads), where grads has the same dict structure as params.
    loss_and_grad = value_and_grad(forward_loss)

    # Adam state: one zero array per parameter.
    first_moment = {k: np.zeros_like(v) for k, v in params.items()}
    second_moment = {k: np.zeros_like(v) for k, v in params.items()}

    def training_step(params, m, v, tokens, step):
        loss, grads = loss_and_grad(params, tokens)
        step_number = step + 1
        # Linear learning-rate decay from learning_rate down to ~0.
        lr_t = learning_rate * (1.0 - step / num_steps)

        # Adam moving averages of gradient and squared gradient.
        new_m = {k: beta1 * m[k] + (1 - beta1) * grads[k] for k in params}
        new_v = {k: beta2 * v[k] + (1 - beta2) * np.square(grads[k]) for k in params}

        # Bias correction (the averages start at 0, so early values are too small).
        bc1 = 1.0 - beta1 ** step_number
        bc2 = 1.0 - beta2 ** step_number

        # Parameter update: param -= lr * m_hat / (sqrt(v_hat) + eps)
        new_params = {
            k: params[k] - lr_t * (new_m[k] / bc1) / (np.sqrt(new_v[k] / bc2) + adam_eps)
            for k in params
        }
        return new_params, new_m, new_v, loss

    loss_history = []
    for step in range(num_steps):
        # One name per step (batch size 1), cycling through the shuffled dataset.
        doc = docs[step % len(docs)]
        # Wrap the name with BOS on both sides: [BOS, c1, c2, ..., BOS].
        encoded = [BOS, *[char_to_id[c] for c in doc], BOS]
        # Truncate to the context window (block_size inputs + 1 for the last target).
        T = min(block_size, len(encoded) - 1)
        tokens = np.asarray(encoded[: T + 1], dtype=np.int64)

        params, first_moment, second_moment, loss_val = training_step(
            params, first_moment, second_moment, tokens, step
        )
        loss_history.append(float(loss_val))

        if verbose:
            print(f"step {step + 1:5d} / {num_steps:5d} | loss {float(loss_val):.4f}", end="\r")
    if verbose:
        print()

    # Hyperparameters needed later by generate().
    hp = dict(n_layer=n_layer, n_embd=n_embd, block_size=block_size, n_head=n_head, head_dim=head_dim)
    return params, hp, loss_history


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
def generate(params, hp, id_to_char, BOS, vocab_size, rng, temperature=0.5):
    n_layer, n_embd, block_size, n_head, head_dim = (
        hp["n_layer"], hp["n_embd"], hp["block_size"], hp["n_head"], hp["head_dim"]
    )
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")

    # KV cache: for every layer, the keys and values of all tokens processed so far.
    # This way each new token only needs its own q/k/v computed, not the whole prefix.
    ks = [[] for _ in range(n_layer)]
    vs = [[] for _ in range(n_layer)]
    token_id = BOS           # generation starts from the BOS token
    out_chars = []

    for pos in range(block_size):
        # Process ONE token (a vector, not a matrix), so we use W @ x here
        # instead of x @ W.T as in training.
        x = params["wte"][token_id] + params["wpe"][pos]
        x = rmsnorm(x)

        for li in range(n_layer):
            residual = x
            xn = rmsnorm(x)

            q = params[f"layer{li}.attn_wq"] @ xn
            k = params[f"layer{li}.attn_wk"] @ xn
            v = params[f"layer{li}.attn_wv"] @ xn

            # Append this token's key/value to the cache.
            ks[li].append(k)
            vs[li].append(v)

            K = np.stack(ks[li])     # (t, n_embd): keys of all tokens so far
            V = np.stack(vs[li])
            t = K.shape[0]

            # Split into heads. Only the newest token queries, and it attends to
            # everything cached (all past + itself), so no causal mask is needed.
            qh = q.reshape(n_head, head_dim)
            kh = K.reshape(t, n_head, head_dim).transpose(1, 0, 2)   # (n_head, t, head_dim)
            vh = V.reshape(t, n_head, head_dim).transpose(1, 0, 2)

            scores = np.einsum("hd,htd->ht", qh, kh) / (head_dim ** 0.5)
            weights = softmax(scores)
            out = np.einsum("ht,htd->hd", weights, vh).reshape(n_embd)

            x = params[f"layer{li}.attn_wo"] @ out + residual

            residual = x
            xn = rmsnorm(x)
            hidden = np.maximum(0, params[f"layer{li}.mlp_fc1"] @ xn)
            x = params[f"layer{li}.mlp_fc2"] @ hidden + residual

        logits = params["lm_head"] @ x
        # Temperature: <1 sharpens the distribution (safer, more repetitive),
        # >1 flattens it (more random).
        probs = softmax(logits / temperature)

        # Sample the next token from the predicted distribution.
        token_id = int(rng.choice(vocab_size, p=np.asarray(probs)))

        if token_id == BOS:          # model decided the name is finished
            break
        out_chars.append(id_to_char[token_id])

    return "".join(out_chars), rng


def sample_names(params, hp, id_to_char, BOS, vocab_size, rng, n=20, temperature=0.5):
    # Generate n names by calling generate() repeatedly (sharing the same RNG).
    names = []
    for _ in range(n):
        name, rng = generate(params, hp, id_to_char, BOS, vocab_size, rng, temperature)
        names.append(name)
    return names, rng
