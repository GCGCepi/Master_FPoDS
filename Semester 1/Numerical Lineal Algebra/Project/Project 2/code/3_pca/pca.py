"""
Project 2 NLA - Part 3: principal component analysis through the SVD.

Notation of the statement: X in R^{m x n} holds n observations (columns) of
m variables (rows).  After centring (covariance PCA) or standardising
(correlation PCA) each variable,

    Y = X^T / sqrt(n - 1),   Y^T Y = C_X,   Y = U S V^T (reduced SVD)

  * s_i^2 = lambda_i are the variances of the principal components,
    s_i is their standard deviation, s_i^2 / sum_j s_j^2 the portion of variance;
  * the columns of V are the principal directions (loadings);
  * V^T X are the data in the PCA coordinates.

Datasets:
  example.dat : 16 observations (rows of the file) of 4 variables (columns)
  RCsGoff.csv : 58581 genes (variables, rows) measured in 20 samples (observations)

Outputs (in this folder):
  results_example.txt         covariance and correlation PCA of example.dat
  example_pca_cov.csv         example.dat in PCA coordinates (covariance)
  example_pca_corr.csv        example.dat in PCA coordinates (correlation)
  RCsGoff_pca.csv             Sample,PC1,...,PC20,Variance
  results_RCsGoff.txt         summary for RCsGoff
  fig_*.pdf                   scree plots and PC1-PC2 scatter

Run:  python pca.py
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def pca(X, standardize=False):
    """PCA of X (m variables x n observations) via the SVD of Y = X^T/sqrt(n-1).
    Returns s (std. of PCs), V (loadings, columns), Z = V^T Xc (new coordinates)
    and the portion of the total variance of each PC."""
    m, n = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    if standardize:
        Xc = Xc / X.std(axis=1, ddof=1, keepdims=True)
    Y = Xc.T / np.sqrt(n - 1)
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    V = Vt.T
    # fix the sign of every direction (largest loading positive) for reproducibility
    signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    V = V * signs
    Z = V.T @ Xc
    portion = s ** 2 / np.sum(s ** 2)
    return s, V, Z, portion


def n_components(s, portion, standardize):
    """Number of PCs suggested by the Kaiser rule and the 3/4-of-variance rule."""
    lam = s ** 2
    # Kaiser: keep components whose variance exceeds the mean variance
    # (= 1 for the correlation matrix)
    kaiser = int(np.sum(lam > (1.0 if standardize else lam.mean())))
    three_q = int(np.searchsorted(np.cumsum(portion), 0.75) + 1)
    return kaiser, three_q


def scree(ax, portion, title, nmax=None):
    k = len(portion) if nmax is None else min(nmax, len(portion))
    idx = np.arange(1, k + 1)
    ax.bar(idx, 100 * portion[:k], color="C0", alpha=0.7, label="variance of PC$_i$")
    ax.plot(idx, 100 * np.cumsum(portion)[:k], "o-", color="C3", label="accumulated")
    ax.axhline(75, ls="--", color="0.5", lw=1)
    ax.set_xticks(idx); ax.set_xlabel("principal component"); ax.set_ylabel("% of total variance")
    ax.set_title(title); ax.legend(fontsize=8)


def example():
    data = np.loadtxt(os.path.join(HERE, "example.dat"))  # 16 x 4: rows = observations
    X = data.T                                              # 4 variables x 16 observations
    m, n = X.shape
    out = ["PCA of example.dat: %d variables, %d observations" % (m, n), ""]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (label, std) in zip(axes, (("covariance", False), ("correlation", True))):
        s, V, Z, portion = pca(X, standardize=std)
        kaiser, tq = n_components(s, portion, std)
        out += ["=" * 70, "PCA on the %s matrix" % label, "=" * 70]
        out.append("%4s %14s %12s %12s %12s" % ("PC", "eigenvalue", "std. dev.", "% variance", "% accum."))
        for i in range(len(s)):
            out.append("%4d %14.6f %12.6f %12.4f %12.4f" % (i + 1, s[i] ** 2, s[i], 100 * portion[i],
                                                            100 * np.cumsum(portion)[i]))
        out.append("")
        out.append("Loadings (columns = PC1..PC%d, rows = variables x1..x%d):" % (len(s), m))
        for j in range(m):
            out.append("  x%d " % (j + 1) + " ".join("%9.5f" % v for v in V[j]))
        out.append("")
        out.append("Dataset in PCA coordinates V^T X (rows = observations, columns = PCs):")
        for j in range(n):
            out.append("  obs %2d " % (j + 1) + " ".join("%10.5f" % z for z in Z[:, j]))
        out.append("")
        out.append("Kaiser rule: %d PCs;  3/4 of the total variance: %d PCs" % (kaiser, tq))
        out.append("")
        header = "observation," + ",".join("PC%d" % (i + 1) for i in range(len(s)))
        np.savetxt(os.path.join(HERE, "example_pca_%s.csv" % ("corr" if std else "cov")),
                   np.column_stack([np.arange(1, n + 1), Z.T]), delimiter=",", header=header,
                   comments="", fmt=["%d"] + ["%.8f"] * len(s))
        scree(ax, portion, "example.dat, %s matrix" % label)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_scree_example.pdf")); plt.close(fig)
    with open(os.path.join(HERE, "results_example.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


def rcsgoff():
    path = os.path.join(HERE, "RCsGoff.csv")
    with open(path) as f:
        samples = f.readline().strip().split(",")[1:]
    X = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, len(samples) + 1))
    m, n = X.shape                                     # 58581 genes x 20 samples
    s, V, Z, portion = pca(X)                          # covariance matrix
    # V has n = 20 columns; the last one corresponds to sigma ~ 0 (centred data has rank <= n-1)
    with open(os.path.join(HERE, "RCsGoff_pca.csv"), "w") as f:
        f.write("Sample," + ",".join("PC%d" % (i + 1) for i in range(n)) + ",Variance\n")
        for j in range(n):
            f.write(samples[j] + "," + ",".join("%.6f" % z for z in Z[:, j]) +
                    ",%.10f\n" % portion[j])
    kaiser, tq = n_components(s, portion, False)
    out = ["PCA (covariance) of RCsGoff.csv: %d genes (variables), %d samples (observations)" % (m, n), "",
           "%4s %16s %14s %12s %12s" % ("PC", "eigenvalue", "std. dev.", "% variance", "% accum.")]
    for i in range(n):
        out.append("%4d %16.6e %14.6e %12.6f %12.6f" % (i + 1, s[i] ** 2, s[i], 100 * portion[i],
                                                        100 * np.cumsum(portion)[i]))
    out += ["", "Kaiser rule: %d PCs;  3/4 of the total variance: %d PCs" % (kaiser, tq),
            "Note: the centred data have rank <= n - 1 = %d, so PC%d carries no variance." % (n - 1, n)]
    with open(os.path.join(HERE, "results_RCsGoff.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))

    # PC1 vs PC2 scatter, coloured by day
    days = [sm.split("_")[0] for sm in samples]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for i, d in enumerate(dict.fromkeys(days)):
        idx = [j for j in range(n) if days[j] == d]
        ax.scatter(Z[0, idx], Z[1, idx], s=40, color=plt.cm.viridis(i / 6), label=d, edgecolor="k", lw=0.4)
    ax.set_xlabel("PC1: %.4f %% variance" % (100 * portion[0]))
    ax.set_ylabel("PC2: %.4f %% variance" % (100 * portion[1]))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_RCsGoff_pc12.pdf")); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    scree(ax, portion, "RCsGoff.csv, covariance matrix", nmax=n)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_scree_RCsGoff.pdf")); plt.close(fig)


if __name__ == "__main__":
    example()
    rcsgoff()
