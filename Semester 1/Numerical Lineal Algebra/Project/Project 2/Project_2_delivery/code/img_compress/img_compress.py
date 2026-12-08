"""
Tag: img_compress
Image compression with the truncated SVD (best rank k approximation, Eckart-Young).

Every colour image is a m x n x 3 array. Each RGB channel is a matrix A_c, and its SVD
A_c = U_c S_c V_c^T is truncated after the first k terms. The same k is used in the 3 channels.

For each image and for each target percentage of the Frobenius norm captured (96, 99, 99.5, 99.8 and
99.9 %) the script takes the smallest k that reaches it, and computes
  * captured = ||A_k||_F / ||A||_F   (proportion of the Frobenius norm kept, 3 channels together)
  * error    = ||A - A_k||_F / ||A||_F = sqrt(1 - captured^2)
  * ratio    = k (m + n + 1) / (m n)  (compression ratio of the stored SVD factors)
and saves the compressed image as JPEG (quality 95) in compressed/, with the value of k and the
percentage captured in the name:  <image>_F<captured>pct_k<k>.jpeg

Run:  python img_compress.py     (reads images/*.jpeg, writes compressed/, results.txt, captured_vs_k.png)
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMAGES = ["chubby_seal", "buda_and_me", "the_kiss"]
TARGETS = [96, 99, 99.5, 99.8, 99.9]   # target % of the Frobenius norm captured (smallest k that reaches each one)
QUALITY = 95

os.makedirs("compressed", exist_ok=True)
out = []


def log(s=""):
    print(s)
    out.append(s)


def kb(nbytes):
    return nbytes / 1024


curves = {}
for name in IMAGES:
    path = f"images/{name}.jpeg"
    A = np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255.0   # entries in [0, 1]
    m, n, _ = A.shape
    # SVD of each channel
    svds = [np.linalg.svd(A[:, :, c], full_matrices=False) for c in range(3)]
    s2 = np.array([s ** 2 for (_, s, _) in svds])                           # 3 x min(m,n)
    total = s2.sum()                                                         # ||A||_F^2
    cum = np.cumsum(s2.sum(axis=0))                                          # sum_{i<=k} over the 3 channels
    captured_all = np.sqrt(cum / total)
    curves[name] = captured_all

    log("=" * 78)
    log(f"{name}: {m} x {n} pixels, 3 channels, original file {kb(os.path.getsize(path)):.1f} KB")
    log("=" * 78)
    err_all = np.sqrt(np.maximum(1 - captured_all ** 2, 0))
    log(f"{'target capt. %':>15} {'k':>5} {'captured %':>11} {'error %':>9} {'ratio %':>9} {'file KB':>9}")
    done = {}
    for t in TARGETS:
        k = int(np.argmax(captured_all >= t / 100)) + 1                       # smallest k with captured >= target
        if k not in done:
            chans = []
            for (U, s, Vt) in svds:
                chans.append((U[:, :k] * s[:k]) @ Vt[:k, :])
            Ak = np.clip(np.stack(chans, axis=2), 0, 1)
            fname = f"compressed/{name}_F{100 * captured_all[k - 1]:.2f}pct_k{k:04d}.jpeg"
            Image.fromarray(np.rint(Ak * 255).astype(np.uint8)).save(fname, quality=QUALITY)
            done[k] = fname
        cap, err = captured_all[k - 1], err_all[k - 1]
        ratio = k * (m + n + 1) / (m * n)
        log(f"{t:>15} {k:>5} {100 * cap:>11.2f} {100 * err:>9.2f} {100 * ratio:>9.2f} {kb(os.path.getsize(done[k])):>9.1f}")
    log()

# captured proportion and error against k, for the three images
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for name, cap in curves.items():
    k = np.arange(1, len(cap) + 1)
    ax[0].plot(k, 100 * cap, label=name)
    ax[1].plot(k, 100 * np.sqrt(np.maximum(1 - cap ** 2, 1e-30)), label=name)
ax[0].set_xscale("log"); ax[0].set_xlabel("k"); ax[0].set_ylabel("captured (%)"); ax[0].grid(alpha=.3)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("k"); ax[1].set_ylabel("error (%)")
ax[1].set_ylim(bottom=1e-2); ax[1].grid(alpha=.3); ax[1].legend()
fig.tight_layout()
fig.savefig("captured_vs_k.png", dpi=200)

open("results.txt", "w").write("\n".join(out) + "\n")
