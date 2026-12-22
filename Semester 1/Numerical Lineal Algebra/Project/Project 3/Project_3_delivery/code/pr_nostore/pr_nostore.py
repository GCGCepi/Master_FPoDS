"""
Tag: pr_nostore
PageRank vector of M_m = (1 - m) A + m S with the power method, without storing matrices.

Following the three points of Exercise 2:
  1. from the vectors that store the link matrix G, obtain for each page j the set
     L[j] = {i : g_ij = 1} of the pages that page j links to;
  2. compute n[j] as the length of L[j];
  3. iterate x_(k+1) = M_m x_k with a loop over the pages, without building any matrix,
     until ||x_(k+1) - x_k||_inf < tol.

Data: p2p-Gnutella30.mtx (SuiteSparse Matrix Collection), in this folder. After the size line,
each line "j i" is a link from page j to page i, that is, g_ij = 1. The matrix is never loaded.

Run:  python pr_nostore.py
Writes results.txt and pr_vector.csv (page, score) in this folder.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder


import numpy as np

m = 0.15
tol = 1e-10

# the link matrix is stored as two vectors: page source[k] links to page target[k]
data = np.loadtxt("p2p-Gnutella30.mtx", comments="%", dtype=int, usecols=(0, 1))
size = data[0, 0]                                  # first line: rows, columns, links
source = data[1:, 0] - 1                           # pages numbered from 0
target = data[1:, 1] - 1

# 1. sets L[j]
L = [[] for _ in range(size)]
for j, i in zip(source.tolist(), target.tolist()):
    L[j].append(i)
del data, source, target

# 2. values n[j]
n = [len(Lj) for Lj in L]


def product(xc):
    """M_m xc, for a vector xc whose entries add up to 1."""
    x = np.zeros(size)
    for j in range(size):
        if n[j] == 0:
            x = x + xc[j] / size
        else:
            for i in L[j]:
                x[i] = x[i] + xc[j] / n[j]
    return (1 - m) * x + m / size


# 3. power method
x = np.full(size, 1.0 / size)
for it in range(1, 1001):
    x_new = product(x)
    diff = np.max(np.abs(x_new - x))
    x = x_new
    if diff < tol:
        break
else:
    raise RuntimeError("no convergence")

order = sorted(range(size), key=lambda k: -x[k])
out = [
    f"m = {m}, tol = {tol:g}",
    f"pages = {size}, links = {sum(n)}, dangling pages = {n.count(0)}",
    f"iterations = {it}",
    f"last ||x_(k+1) - x_k||_inf = {diff:.3e}",
    f"sum of x = {x.sum():.15f}",
]
other = "../pr_power/pr_vector.csv"
if os.path.exists(other):
    y = np.loadtxt(other, delimiter=",", skiprows=1, usecols=1)
    out.append(f"||x - x(pr_power)||_inf = {np.max(np.abs(x - y)):.3e}")
out += ["", "ten pages with the highest score (numbered as in the .mtx file)", "rank   page        score"]
out += [f"{r:4d}  {p + 1:5d}  {x[p]:.6e}" for r, p in enumerate(order[:10], 1)]
for line in out:
    print(line)
with open("results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
with open("pr_vector.csv", "w") as f:
    f.write("page,score\n")
    f.writelines(f"{k + 1},{v:.15e}\n" for k, v in enumerate(x))
