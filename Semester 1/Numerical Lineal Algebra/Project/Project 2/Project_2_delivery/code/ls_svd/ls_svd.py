"""
Tag: ls_svd
Least squares problem solved with the SVD and compared with the QR factorization.

  * svd_ls     : minimum norm LS solution  x = V_r S_r^{-1} U_r^T b  (truncated SVD)
  * qr_ls      : full rank LS solution through the thin QR factorization
  * qr_piv_ls  : rank deficient LS (basic solution) through QR with column pivoting

Datasets: datafile.csv (polynomial fit of 500 points) and datafile2.csv
(15 x 11 rank deficient matrix A in the first 11 columns, b in the last one).
Run:  python ls_svd.py      (writes results.txt and fit_datafile.png)
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # inputs and outputs live in this folder
import numpy as np
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.set_printoptions(precision=6, linewidth=120)
out = []


def log(s=""):
    print(s)
    out.append(s)


def svd_ls(A, b, tol=None):
    """Minimum 2-norm solution of min ||Ax-b|| using the (truncated) reduced SVD."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if tol is None:
        tol = max(A.shape) * np.finfo(float).eps * s[0]
    r = int(np.sum(s > tol))                 # numerical rank
    c = U[:, :r].T @ b
    x = Vt[:r, :].T @ (c / s[:r])
    return x, r, s


def qr_ls(A, b):
    """Full rank LS: A = Q1 R1, solve R1 x = Q1^T b."""
    Q1, R1 = np.linalg.qr(A, mode="reduced")
    return sla.solve_triangular(R1, Q1.T @ b)


def qr_piv_ls(A, b, tol=None):
    """Rank deficient LS: A P = Q R, basic solution (v = 0, R11 u = c)."""
    m, n = A.shape
    Q, R, piv = sla.qr(A, pivoting=True)
    if tol is None:
        tol = max(m, n) * np.finfo(float).eps * abs(R[0, 0])
    r = int(np.sum(np.abs(np.diag(R)) > tol))
    c = Q.T @ b
    u = sla.solve_triangular(R[:r, :r], c[:r])
    z = np.zeros(n)
    z[piv[:r]] = u                           # undo the permutation, v = 0
    return z, r


def report(name, A, b, x):
    log(f"  {name:<22} ||Ax-b|| = {np.linalg.norm(A @ x - b):.15e}   ||x|| = {np.linalg.norm(x):.12e}")


# ---------------------------------------------------------------- datafile.csv
d = np.loadtxt("datafile.csv")
xd, yd = d[:, 0], d[:, 1]
log("=" * 78)
log("DATAFILE.CSV: polynomial fitting of 500 points (A = Vandermonde matrix)")
log("=" * 78)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(xd, yd, ".", ms=3, color="grey", label="data")
for deg in (2,):
    A = np.vander(xd, deg + 1, increasing=True)
    b = yd
    xs, r, s = svd_ls(A, b)
    xq = qr_ls(A, b)
    # normal equations (Cholesky), only as a reference
    try:
        G = np.linalg.cholesky(A.T @ A)
        xn = sla.solve_triangular(G.T, sla.solve_triangular(G, A.T @ b, lower=True))
    except np.linalg.LinAlgError:
        xn = np.full(A.shape[1], np.nan)
    xr = np.linalg.lstsq(A, b, rcond=None)[0]          # reference
    log(f"\nDegree {deg}:  A is {A.shape[0]}x{A.shape[1]},  cond(A) = {np.linalg.cond(A):.4e},  numerical rank = {r}")
    log(f"  singular values: {s}")
    report("SVD", A, b, xs)
    report("QR", A, b, xq)
    report("Normal eq. (Cholesky)", A, b, xn)
    log(f"  coefficients SVD: {xs}")
    log(f"  coefficients QR : {xq}")
    log(f"  ||x_SVD - x_QR||            = {np.linalg.norm(xs - xq):.3e}")
    log(f"  ||x_SVD - x_QR||/||x_SVD||  = {np.linalg.norm(xs - xq) / np.linalg.norm(xs):.3e}")
    log(f"  ||x_SVD - x_ref||/||x_ref|| = {np.linalg.norm(xs - xr) / np.linalg.norm(xr):.3e}   (numpy lstsq)")
    log(f"  ||x_NE  - x_SVD||            = {np.linalg.norm(xn - xs):.3e}")
    log(f"  ||x_NE  - x_SVD||/||x_SVD|| = {np.linalg.norm(xn - xs) / np.linalg.norm(xs):.3e}")
    t = np.linspace(xd.min(), xd.max(), 400)
    ax.plot(t, np.vander(t, deg + 1, increasing=True) @ xs, label=f"SVD, degree {deg}")
# is degree 2 enough? residual of the SVD fit for degrees 2, 3 and 4
log("\nResidual of the SVD fit for increasing degree (is degree 2 enough?)")
prev = None
for deg in (2, 3, 4):
    A = np.vander(xd, deg + 1, increasing=True)
    xs, _, _ = svd_ls(A, yd)
    res = np.linalg.norm(A @ xs - yd)
    gain = "" if prev is None else f"   decrease with respect to degree {deg-1}: {100 * (prev - res) / prev:.3f} %"
    log(f"  degree {deg}:  ||Ax-b|| = {res:.6f}{gain}")
    prev = res
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(); fig.tight_layout()
fig.savefig("fit_datafile.png", dpi=200)

# --------------------------------------------------------------- datafile2.csv
e = np.loadtxt("datafile2.csv", delimiter=",")
A, b = e[:, :-1], e[:, -1]
log("\n" + "=" * 78)
log("DATAFILE2.CSV: rank deficient LS problem, A is %dx%d" % A.shape)
log("=" * 78)
xs, r, s = svd_ls(A, b)
xp, rq = qr_piv_ls(A, b)
xr = np.linalg.pinv(A) @ b
log(f"  singular values: {s}")
log(f"  numerical rank: SVD = {r}, QR with pivoting = {rq}, cond of the nonzero part = {s[r-1]**-1 * s[0]:.4e}")
report("SVD (min norm)", A, b, xs)
report("QR pivoting (basic)", A, b, xp)
log(f"  ||x_SVD - pinv(A) b|| = {np.linalg.norm(xs - xr):.3e}   (reference)")
log(f"  ||x_SVD - x_QR||      = {np.linalg.norm(xs - xp):.3e}")
log(f"  x_SVD = {xs}")
log(f"  x_QR  = {xp}")
log(f"  nonzero entries of x_QR: {int(np.sum(xp != 0))}  (basic solution has n - r = {A.shape[1]-r} zeros)")
# both differ by an element of Ker(A): check it
dk = xp - xs
log(f"  ||A (x_QR - x_SVD)|| = {np.linalg.norm(A @ dk):.3e}   (the difference lies in Ker(A))")
log(f"  |cos(x_SVD, x_QR - x_SVD)| = {abs(xs @ dk) / (np.linalg.norm(xs) * np.linalg.norm(dk)):.3e}   (x_SVD is orthogonal to Ker(A) up to rounding)")
# what happens if the numerical rank is wrongly taken as full (no truncation)
xf, _, _ = svd_ls(A, b, tol=0.0)
log(f"  WITHOUT truncation (tol = 0): ||Ax-b|| = {np.linalg.norm(A @ xf - b):.6e}, ||x|| = {np.linalg.norm(xf):.6e}")
np.savetxt("solutions_datafile2.csv", np.column_stack([xs, xp]), delimiter=",", header="x_SVD,x_QR_basic", comments="")

open("results.txt", "w").write("\n".join(out) + "\n")
