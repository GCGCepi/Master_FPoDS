"""
Tag: pca
Principal component analysis (PCA) with the SVD.

The data matrix X has m variables (rows) and n observations (columns). Each variable is centred
(and, for the correlation matrix, also divided by its standard deviation). With
    Y = X^T / sqrt(n - 1),   Y^T Y = C_X   (covariance or correlation matrix),
the reduced SVD Y = U S V^T gives
  * lambda_i = s_i^2            variance of the i-th principal component
  * s_i^2 / sum_j s_j^2         portion of the total variance of the i-th principal component
  * s_i                         standard deviation of the i-th principal component
  * V                           loadings (principal components in terms of the old variables)
  * V^T X                       data in the new PCA coordinates
The covariance matrix itself is never built.

Number of principal components:
  * Kaiser rule: keep the components with lambda_i >= mean of the lambdas (that is, lambda_i >= 1
    for the correlation matrix)
  * 3/4 rule: keep the smallest number of components that explains at least 75% of the variance
  * Scree plot: plot of the lambdas, keep the components before the "elbow"

Datasets:
  * example.dat: 16 observations (rows of the file) of 4 variables, covariance and correlation
  * RCsGoff.csv: 58581 genes (variables, rows of the file) and 20 samples (observations), covariance

Run:  python pca.py
Writes results.txt, example_cov.csv, example_corr.csv, RCsGoff_PCA.csv, scree_example.png,
scree_RCsGoff.png and RCsGoff_PC1_PC2.png.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = []


def log(s=""):
    print(s)
    out.append(s)


def pca(X, matrix="covariance"):
    """X: m variables x n observations. Returns variances (lambda), portions, std devs, V, new coordinates."""
    n = X.shape[1]
    Xc = X - X.mean(axis=1, keepdims=True)
    if matrix == "correlation":
        Xc = Xc / X.std(axis=1, ddof=1, keepdims=True)
    Y = Xc.T / np.sqrt(n - 1)
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    lam = s**2
    portion = lam / lam.sum()
    Z = Vt @ Xc          # new coordinates: row i = i-th principal component, column j = observation j
    return lam, portion, s, Vt.T, Z


def kaiser(lam):
    return int(np.sum(lam >= lam.mean()))


def rule_34(portion):
    return int(np.argmax(np.cumsum(portion) >= 0.75)) + 1


def report(name, lam, portion, std, V, Z, obs_names, write_coords=True):
    log(f"--- {name} ---")
    log(f"{'PC':>5} {'variance':>14} {'portion (%)':>12} {'cumul. (%)':>11} {'std dev':>12}")
    cum = np.cumsum(portion)
    for i in range(len(lam)):
        log(f"{'PC' + str(i + 1):>5} {lam[i]:14.6g} {100 * portion[i]:12.4f} {100 * cum[i]:11.4f} {std[i]:12.6g}")
    log(f"Kaiser rule (variance >= mean variance = {lam.mean():.6g}): {kaiser(lam)} components")
    log(f"3/4 of the total variance rule: {rule_34(portion)} components")
    if write_coords:
        log("Loadings (columns = principal components, rows = original variables):")
        for row in V:
            log("  " + "  ".join(f"{v:9.4f}" for v in row))
        log("Data in the new PCA coordinates (rows = observations, columns = principal components):")
        for j, nm in enumerate(obs_names):
            log(f"  {nm:>8} " + "  ".join(f"{v:9.4f}" for v in Z[:, j]))
    log()


def scree(ax, lam, title):
    k = np.arange(1, len(lam) + 1)
    ax.plot(k, lam, "o-")
    ax.axhline(lam.mean(), color="gray", ls="--", lw=1, label="mean variance (Kaiser)")
    ax.set_xticks(k)
    ax.set_xlabel("principal component")
    ax.set_ylabel("variance (eigenvalue)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)


# ---------------- example.dat ----------------
D = np.loadtxt("example.dat")          # 16 observations x 4 variables
X = D.T                                # 4 variables x 16 observations
obs = [f"obs{j + 1}" for j in range(X.shape[1])]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, matrix in zip(axes, ["covariance", "correlation"]):
    lam, portion, std, V, Z = pca(X, matrix)
    report(f"example.dat, {matrix} matrix", lam, portion, std, V, Z, obs)
    df = pd.DataFrame(Z.T, columns=[f"PC{i + 1}" for i in range(Z.shape[0])])
    df.insert(0, "Observation", obs)
    df.to_csv(f"example_{ {'covariance': 'cov', 'correlation': 'corr'}[matrix]}.csv", index=False)
    scree(ax, lam, f"example.dat, {matrix} matrix")
fig.tight_layout()
fig.savefig("scree_example.png", dpi=200)

# ---------------- RCsGoff.csv ----------------
d = pd.read_csv("RCsGoff.csv", index_col=0)   # 58581 genes x 20 samples
X = d.values.astype(float)
samples = list(d.columns)
lam, portion, std, V, Z = pca(X, "covariance")
report(f"RCsGoff.csv, covariance matrix ({X.shape[0]} variables, {X.shape[1]} observations)",
       lam, portion, std, V, Z, samples, write_coords=False)

df = pd.DataFrame(Z.T, columns=[f"PC{i + 1}" for i in range(Z.shape[0])])
df.insert(0, "Sample", samples)
df["Variance"] = portion               # row i: portion of the total variance of PC i
df.to_csv("RCsGoff_PCA.csv", index=False)
log("RCsGoff_PCA.csv written (Sample, PC1, ..., PC20, Variance).")

fig, ax = plt.subplots(figsize=(5.5, 4))
scree(ax, lam, "RCsGoff.csv, covariance matrix")
fig.tight_layout()
fig.savefig("scree_RCsGoff.png", dpi=200)

fig, ax = plt.subplots(figsize=(6, 4.5))
days = [s.split("_")[0] for s in samples]
for day in dict.fromkeys(days):
    idx = [j for j, dd in enumerate(days) if dd == day]
    ax.scatter(Z[0, idx], Z[1, idx], label=day, s=40)
ax.set_xlabel(f"PC1: {100 * portion[0]:.10f} % variance")
ax.set_ylabel(f"PC2: {100 * portion[1]:.10f} % variance")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("RCsGoff_PC1_PC2.png", dpi=200)

with open("results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
