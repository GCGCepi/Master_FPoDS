"""
Tag: link_matrix
Description of the link matrix G of p2p-Gnutella30.mtx and picture of its sparsity pattern.

Convention (statement of the project): g_ij = 1 if page j has a link to page i, so the
out-degree of page j is n_j = sum_i g_ij (sum of column j), and page j is dangling if n_j = 0.

Data: p2p-Gnutella30.mtx (SuiteSparse Matrix Collection), in this folder. Each entry "i j" of the
file is a link from page i to page j, so G is the transpose of the matrix stored in the file.

Run:  python link_matrix.py
Writes results.txt and link_matrix.png in this folder.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# the file stores a link i -> j as the entry (i, j): transposed, so that g_ij = 1 if j links to i
G = sp.csc_matrix(sio.mmread("p2p-Gnutella30.mtx").T)
n = G.shape[0]
nj = np.asarray(G.sum(axis=0)).ravel()        # out-degrees (column sums)
indeg = np.asarray(G.sum(axis=1)).ravel()     # in-degrees (row sums)

out = [
    f"pages n = {n}",
    f"links (nonzero entries of G) = {G.nnz}",
    f"density nnz / n^2 = {G.nnz / n**2:.3e}",
    f"mean number of links per page = {G.nnz / n:.3f}",
    f"dangling pages (n_j = 0) = {int((nj == 0).sum())}",
    f"maximum out-degree = {int(nj.max())}, maximum in-degree = {int(indeg.max())}",
    f"pages without incoming links = {int((indeg == 0).sum())}",
    f"memory of G as a dense matrix of float64 = {n * n * 8 / 2**30:.2f} GiB",
]
for line in out:
    print(line)
with open("results.txt", "w") as f:
    f.write("\n".join(out) + "\n")

fig, ax = plt.subplots(figsize=(5, 5))
ax.spy(G, markersize=0.15, color="#1f4e79")
ax.set_xlabel("column $j$ (page with the link)")
ax.set_ylabel("row $i$ (linked page)")
ax.xaxis.set_label_position("top")
fig.tight_layout()
fig.savefig("link_matrix.png", dpi=200)
