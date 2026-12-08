"""
Tag: ls_multi
A simple LS problem with infinitely many solutions.

A (3x3) has rank 2 (third column = 4 * first - 4 * second), so Ker(A) = span{(4,-4,-1)}
and every LS solution has the form  x = A^+ b + t * k,  k in Ker(A).
The script computes A^+ b with the SVD, the kernel, the family of solutions,
checks that all of them have the same residual and that t = 0 gives the
minimum norm one. Exact fractions are recovered as a check.
Run:  python ls_multi.py   (writes results.txt and norm_vs_t.png)
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.set_printoptions(precision=6, suppress=True)
out = []


def log(s=""):
    print(s)
    out.append(s)


A = np.array([[ 1.,  0.,  4.],
              [ 4.,  4.,  0.],
              [-1., -2.,  4.]])
b = np.array([1., 1., 2.])

# --- SVD and minimum norm solution x = V_r S_r^{-1} U_r^T b
U, s, Vt = np.linalg.svd(A)
tol = max(A.shape) * np.finfo(float).eps * s[0]
r = int(np.sum(s > tol))
x0 = Vt[:r].T @ ((U[:, :r].T @ b) / s[:r])
k = Vt[r:].T[:, 0]                       # unit vector spanning Ker(A) (n - r = 1)
k = k / abs(k[2]) * np.sign(k[0])        # rescaled to the integer vector (4, -4, -1)

log("A =");  log(str(A))
log(f"b = {b}")
log(f"singular values = {s}   ->  rank r = {r}")
log(f"b in Im(A)? residual of the best solution = {np.linalg.norm(A @ x0 - b):.6f}  (> 0, so Ax = b has no solution)")
log(f"Ker(A) spanned by k = {k}   (||A k|| = {np.linalg.norm(A @ k):.2e})")
log(f"minimum norm solution x0 = A^+ b = {x0},  ||x0|| = {np.linalg.norm(x0):.6f}")
log(f"||k||^2 = {k @ k:.6f},  ||x0||^2 = {x0 @ x0:.6f}   ->  ||x(t)||^2 = ||x0||^2 + ||k||^2 t^2")
log(f"check with the projector: A A^+ b = {A @ x0}")

log("\nFamily of solutions  x(t) = x0 + t k :")
log(f"{'t':>6} {'x(t)':>38} {'||Ax-b||':>12} {'||x||':>10}")
for t in (-2, -1, 0, 1, 2):
    x = x0 + t * k
    log(f"{t:>6} {str(x):>38} {np.linalg.norm(A @ x - b):>12.6f} {np.linalg.norm(x):>10.6f}")

# --- exact check with rationals (no external libraries): recover the fractions of the
# SVD solution and verify the normal equations A^T (b - A x0) = 0 exactly.
from fractions import Fraction
x0_exact = [Fraction(float(v)).limit_denominator(1000) for v in x0]
k_exact = [Fraction(float(v)).limit_denominator(1000) for v in k]
log("\nExact values (rational reconstruction of the SVD solution):")
log(f"  A^+ b = {[str(v) for v in x0_exact]}")
log(f"  kernel = {[str(v) for v in k_exact]}")
Ax = [sum(Fraction(int(A[i, j])) * x0_exact[j] for j in range(3)) for i in range(3)]
P = [Fraction(int(v)) for v in b]
log(f"  A x0 = {[str(v) for v in Ax]}   (projection of b onto Im(A))")
log(f"  (b - A x0) . columns of A = {[str(sum((P[i] - Ax[i]) * Fraction(int(A[i, j])) for i in range(3))) for j in range(3)]}   (all 0: normal equations hold exactly)")
log(f"  x0 . k = {sum(x0_exact[j] * k_exact[j] for j in range(3))}   (x0 is orthogonal to Ker(A))")

# --- the norm as a function of t
ts = np.linspace(-1, 1, 200)
nrm = [np.linalg.norm(x0 + tt * k) for tt in ts]
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(ts, nrm); ax.plot(0, np.linalg.norm(x0), "o", color="C3", label="minimum norm solution")
ax.set_xlabel("t"); ax.set_ylabel(r"$\|x(t)\|_2$"); ax.legend(); fig.tight_layout()
fig.savefig("norm_vs_t.png", dpi=200)
open("results.txt", "w").write("\n".join(out) + "\n")
