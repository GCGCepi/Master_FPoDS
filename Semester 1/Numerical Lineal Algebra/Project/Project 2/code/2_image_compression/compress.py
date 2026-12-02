"""
Project 2 NLA - Part 2: lossy image compression with the SVD.

For every .jpg in ./images the script
  1. reads the image as one matrix per colour channel (R, G, B) or a single
     matrix for grey images, with entries in [0, 1];
  2. computes the SVD of each channel matrix A = U S V^T;
  3. for several ranks k builds the best rank-k approximation
     A_k = sum_{i<=k} s_i u_i v_i^T  (Eckart-Young) of every channel;
  4. saves the result in ./compressed/<image>/ with a file name that encodes the
     percentage of the Frobenius norm captured,
         <image>_k<k>_fro<percent>.jpg,   percent = 100 ||A_k||_F / ||A||_F
     (for colour images the Frobenius norm of the stacked three channels);
  5. writes results.csv with errors and compression ratios, and some figures.

Remark (a) of the statement is illustrated with astronaut_gray: only the first
(R) channel of a colour image is used, giving a grey picture.

Run:  python compress.py
"""
import os
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "images")
OUT_DIR = os.path.join(HERE, "compressed")
RANKS = [1, 2, 5, 10, 20, 50, 100, 200]


def make_document_image(path):
    """A synthetic scanned-page image (black letters on white) of 1000 x 760 pixels."""
    if os.path.exists(path):
        return
    W, H = 760, 1000
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    try:
        font_t = ImageFont.load_default(size=40)
        font = ImageFont.load_default(size=22)
    except TypeError:  # old Pillow
        font_t = font = ImageFont.load_default()
    d.text((40, 40), "Numerical Linear Algebra", fill=0, font=font_t)
    text = ("The singular value decomposition A = U S V^T writes any matrix as a sum "
            "of rank one matrices s_i u_i v_i^T ordered by importance. Truncating "
            "this sum after k terms gives the best rank k approximation of A in the "
            "2-norm and in the Frobenius norm (Eckart-Young theorem). Images whose "
            "rows are strongly correlated are well approximated with few terms, "
            "whereas text, with many sharp edges, needs many more. ")
    words, lines, cur = (text * 4).split(), [], ""
    for w in words:
        if d.textlength(cur + " " + w, font=font) > W - 80:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = 120
    for ln in lines:
        if y > H - 60:
            break
        d.text((40, y), ln, fill=0, font=font)
        y += 32
    img.save(path, quality=95)


def load_channels(path, first_channel_only=False):
    img = np.asarray(Image.open(path)).astype(float) / 255.0
    if img.ndim == 2:
        return [img]
    img = img[:, :, :3]
    if first_channel_only:
        return [img[:, :, 0]]
    return [img[:, :, c] for c in range(3)]


def to_image(channels):
    arr = np.clip(np.stack(channels, axis=-1) if len(channels) > 1 else channels[0], 0, 1)
    return Image.fromarray((255 * arr).round().astype(np.uint8))


def compress(name, channels, writer):
    m, n = channels[0].shape
    nc = len(channels)
    svds = [np.linalg.svd(A, full_matrices=False) for A in channels]
    sing = [s for _, s, _ in svds]
    tot2 = sum(np.sum(s ** 2) for s in sing)          # ||A||_F^2 (all channels)
    norm2 = max(s[0] for s in sing)                   # max_c ||A^c||_2
    folder = os.path.join(OUT_DIR, name)
    os.makedirs(folder, exist_ok=True)
    for f in os.listdir(folder):
        os.remove(os.path.join(folder, f))
    approx = {}
    for k in [k for k in RANKS if k < min(m, n)] + [min(m, n)]:
        cap2 = sum(np.sum(s[:k] ** 2) for s in sing)
        captured = 100 * np.sqrt(cap2 / tot2)          # % of Frobenius norm captured
        rel_F = np.sqrt(max(tot2 - cap2, 0) / tot2)    # ||A - A_k||_F / ||A||_F
        rel_2 = max((s[k] if k < len(s) else 0.0) for s in sing) / norm2
        Ak = [(U[:, :k] * s[:k]) @ Vt[:k] for U, s, Vt in svds]
        fname = "%s_k%03d_fro%.2f.jpg" % (name, k, captured)
        to_image(Ak).save(os.path.join(folder, fname), quality=95)
        ratio = k * (m + n + 1) / (m * n)               # storage of k triplets vs m n
        writer.writerow([name, m, n, nc, k, "%.4f" % captured, "%.3e" % rel_F, "%.3e" % rel_2,
                         "%.4f" % ratio, fname])
        approx[k] = (Ak, captured)
    return sing, approx


def main():
    make_document_image(os.path.join(IMG_DIR, "document.jpg"))
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = []
    for f in sorted(os.listdir(IMG_DIR)):
        if f.lower().endswith((".jpg", ".jpeg")):
            name = os.path.splitext(f)[0]
            jobs.append((name, load_channels(os.path.join(IMG_DIR, f))))
            if name == "astronaut":
                jobs.append(("astronaut_gray",
                             load_channels(os.path.join(IMG_DIR, f), first_channel_only=True)))
    all_sing, all_approx = {}, {}
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "rows", "cols", "channels", "k", "frobenius_captured_%",
                    "rel_err_F", "rel_err_2", "storage_ratio", "file"])
        for name, ch in jobs:
            print("compressing", name, ch[0].shape, "x", len(ch))
            all_sing[name], all_approx[name] = compress(name, ch, w)

    # Figure 1: normalised singular values and captured Frobenius norm
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, sing in all_sing.items():
        s = np.sqrt(sum(si ** 2 for si in sing))       # combine channels
        ax[0].semilogy(np.arange(1, len(s) + 1), s / s[0], label=name)
        ax[1].plot(np.arange(1, len(s) + 1), 100 * np.sqrt(np.cumsum(s ** 2) / np.sum(s ** 2)), label=name)
    ax[0].set_xlabel("i"); ax[0].set_ylabel(r"$\sigma_i/\sigma_1$"); ax[0].set_title("Singular values")
    ax[1].set_xlabel("k"); ax[1].set_ylabel(r"$100\,\|A_k\|_F/\|A\|_F$"); ax[1].set_xscale("log")
    ax[1].set_title("Frobenius norm captured (%)"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_singular_values.pdf")); plt.close(fig)

    # Figure 2: grids of approximations
    for name in all_approx:
        ks = [k for k in (1, 5, 20, 50, 100) if k in all_approx[name]]
        full = max(all_approx[name])
        ks = ks + [full]
        fig, axes = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 2.8))
        for a, k in zip(axes, ks):
            Ak, cap = all_approx[name][k]
            img = np.clip(np.stack(Ak, -1) if len(Ak) > 1 else Ak[0], 0, 1)
            if name == "document":           # zoom on the upper-left corner to see the letters
                img = img[20:300, 20:420]
            a.imshow(img, cmap="gray", vmin=0, vmax=1)
            a.set_title("k=%d (%.1f%%)" % (k, cap) if k != full else "original", fontsize=9)
            a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_grid_%s.pdf" % name), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
