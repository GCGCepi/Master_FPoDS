"""
Tag: pr_power
PageRank vector of M_m = (1 - m) A + m S with the power method, using sparse matrices.

A = G D, where G is the link matrix (g_ij = 1 if page j links to page i) and D holds 1/n_j
(0 for dangling pages). M_m is dense, so it is never built: the product M_m x is computed as
(1 - m) A x + e (z^T x), with z_j = m/n (page with links) or 1/n (dangling page).

Data: p2p-Gnutella30.mtx (SuiteSparse Matrix Collection), in this folder. Each entry "i j" of the
file is a link from page i to page j, so G is the transpose of the matrix stored in the file.

Run:  python pr_power.py
Writes results.txt and pr_vector.csv (page, score) in this folder.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

m = 0.15
tol = 1e-10

# the file stores a link i -> j as the entry (i, j): transposed, so that g_ij = 1 if j links to i
G = sp.csc_matrix(sio.mmread("p2p-Gnutella30.mtx").T, dtype=float)
n = G.shape[0]
nj = np.asarray(G.sum(axis=0)).ravel()                     # out-degrees
d = np.divide(1.0, nj, out=np.zeros(n), where=nj > 0)
A = (G @ sp.diags(d)).tocsr()
z = np.where(nj > 0, m / n, 1.0 / n)


def product(x):
    """M_m x without building M_m."""
    return (1 - m) * (A @ x) + z @ x


x = np.full(n, 1.0 / n)
for it in range(1, 1001):
    x_new = product(x)
    diff = np.max(np.abs(x_new - x))
    x = x_new
    if diff < tol:
        break
else:
    raise RuntimeError("no convergence")

order = np.argsort(-x, kind="stable")
indeg = np.asarray(G.sum(axis=1)).ravel()
out = [
    f"m = {m}, tol = {tol:g}",
    f"iterations = {it}",
    f"last ||x_(k+1) - x_k||_inf = {diff:.3e}",
    f"||M_m x - x||_inf = {np.max(np.abs(product(x) - x)):.3e}",
    f"sum of x = {x.sum():.15f}",
    f"min of x = {x.min():.6e}, max of x = {x.max():.6e}, 1/n = {1 / n:.6e}",
    "",
    "ten pages with the highest score (numbered as in the .mtx file)",
    "rank   page        score  in-links",
]
for r, p in enumerate(order[:10], 1):
    out.append(f"{r:4d}  {p + 1:5d}  {x[p]:.6e}  {int(indeg[p]):8d}")
for line in out:
    print(line)
with open("results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
np.savetxt("pr_vector.csv", np.column_stack([np.arange(1, n + 1), x]),
           delimiter=",", header="page,score", comments="", fmt=["%d", "%.15e"])
