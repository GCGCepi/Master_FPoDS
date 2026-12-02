"""
Project 2 NLA - Part 1: the least squares problem solved with the SVD.

  * svd_ls     : minimum-norm LS solution x = A^+ b through the reduced SVD
  * qr_ls      : full-rank LS solution through the (Householder) QR factorization
  * qr_ls_basic: basic solution of the rank-deficient LS problem through QR with
                 column pivoting (pr4, Ex. 3)

Datasets (same as in pr4):
  datafile.csv  : 500 points (x_i, y_i) -> polynomial fitting of degree d
  datafile2.csv : 15 x 12 matrix, columns 1..11 give A, column 12 gives b (rank(A) = 10)

A third, hand-made dataset (temperatures measured in Celsius and in Fahrenheit)
illustrates an LS problem with infinitely many solutions.

Run:  python ls_svd.py      (writes results.txt and the figures in this folder)
"""
import os
import numpy as np
import scipy.linalg as sla
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []  # lines of results.txt


def log(s=""):
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def numerical_rank(s, shape, tol=None):
    """Number of singular values above tol (default: max(m,n) * eps * sigma_1)."""
    if tol is None:
        tol = max(shape) * np.finfo(float).eps * s[0]
    return int(np.sum(s > tol)), tol


def svd_ls(A, b, tol=None):
    """Minimum 2-norm solution of min ||Ax - b||_2, x = V_r S_r^{-1} U_r^T b."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)  # reduced SVD
    r, tol = numerical_rank(s, A.shape, tol)
    c = U[:, :r].T @ b
    x = Vt[:r].T @ (c / s[:r])
    return x, r, s


def qr_ls(A, b):
    """Full-rank LS via thin QR: solve R1 x = Q1^T b."""
    Q, R = np.linalg.qr(A, mode="reduced")
    return sla.solve_triangular(R, Q.T @ b)


def qr_ls_basic(A, b, tol=None):
    """Basic solution of the rank-deficient LS problem via QR with pivoting:
    A P = Q R, R = [[R1, S], [0, 0]], take v = 0 and solve R1 u = c."""
    m, n = A.shape
    Q, R, piv = sla.qr(A, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    if tol is None:
        tol = max(m, n) * np.finfo(float).eps * d[0]
    r = int(np.sum(d > tol))
    c = Q[:, :r].T @ b
    u = sla.solve_triangular(R[:r, :r], c)
    x = np.zeros(n)
    x[piv[:r]] = u
    return x, r


def residual(A, x, b):
    return np.linalg.norm(A @ x - b)


# ---------------------------------------------------------------------------
# Dataset 1: polynomial fitting (datafile.csv)
# ---------------------------------------------------------------------------
def dataset1():
    data = np.loadtxt(os.path.join(HERE, "datafile.csv"))
    xs, ys = data[:, 0], data[:, 1]
    log("=" * 78)
    log("DATASET 1: datafile.csv  (m = %d points, polynomial fitting)" % len(xs))
    log("=" * 78)
    log("%3s %3s %11s %11s %11s %11s %11s %11s" % ("deg", "r", "cond2(A)", "res SVD", "res QR",
                                                "|x|_2 SVD", "|x|_2 QR", "rel. diff"))
    rows = []
    for deg in range(1, 13):
        A = np.vander(xs, deg + 1, increasing=True)  # columns 1, x, ..., x^deg
        x_svd, r, s = svd_ls(A, ys)
        x_qr = qr_ls(A, ys)
        rel = np.linalg.norm(x_svd - x_qr) / np.linalg.norm(x_svd)
        rows.append((deg, s[0] / s[-1], residual(A, x_svd, ys), residual(A, x_qr, ys),
                     np.linalg.norm(x_svd), np.linalg.norm(x_qr), rel, r))
        log("%3d %3d %11.3e %11.6f %11.6f %11.4e %11.4e %11.3e" % ((deg, r) + rows[-1][1:7]))
    log()
    for deg in (3, 5):
        A = np.vander(xs, deg + 1, increasing=True)
        x_svd, _, _ = svd_ls(A, ys)
        x_qr = qr_ls(A, ys)
        log("Degree %d coefficients (c_0, ..., c_%d):" % (deg, deg))
        log("  SVD: " + np.array2string(x_svd, precision=8, max_line_width=200))
        log("  QR : " + np.array2string(x_qr, precision=8, max_line_width=200))
    log()

    # figure: data and some fits
    t = np.linspace(xs.min(), xs.max(), 400)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(xs, ys, ".", ms=3, color="0.6", label="data")
    for deg, col in zip((1, 2, 3, 5), ("C0", "C1", "C2", "C3")):
        A = np.vander(xs, deg + 1, increasing=True)
        c, _, _ = svd_ls(A, ys)
        ax[0].plot(t, np.vander(t, deg + 1, increasing=True) @ c, color=col, label="degree %d" % deg)
    ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend(); ax[0].set_title("LS polynomial fits (SVD)")
    R = np.array(rows)
    ax[1].semilogy(R[:, 0], R[:, 6], "o-", label=r"$\|x_{SVD}-x_{QR}\|/\|x_{SVD}\|$")
    ax[1].semilogy(R[:, 0], R[:, 1] * np.finfo(float).eps, "s--", label=r"$\kappa_2(A)\,\varepsilon$")
    ax[1].set_xlabel("degree"); ax[1].legend(); ax[1].set_title("SVD vs QR solution")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_datafile.pdf"))
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# Dataset 2: rank-deficient problem (datafile2.csv)
# ---------------------------------------------------------------------------
def dataset2():
    data = np.loadtxt(os.path.join(HERE, "datafile2.csv"), delimiter=",")
    A, b = data[:, :-1], data[:, -1]
    m, n = A.shape
    log("=" * 78)
    log("DATASET 2: datafile2.csv  (A is %d x %d, b in R^%d)" % (m, n, m))
    log("=" * 78)
    x_svd, r, s = svd_ls(A, b)
    log("Singular values of A:")
    log("  " + np.array2string(s, precision=4, max_line_width=200))
    log("Numerical rank (tol = max(m,n) eps sigma_1): r = %d  ->  rank deficient (n = %d)" % (r, n))
    x_qrb, rq = qr_ls_basic(A, b)
    x_pinv = np.linalg.pinv(A) @ b
    x_np = np.linalg.lstsq(A, b, rcond=None)[0]
    log("rank detected by pivoted QR: %d" % rq)
    log()
    log("%-28s %14s %14s" % ("method", "||Ax-b||_2", "||x||_2"))
    for name, x in (("SVD (minimum norm, ours)", x_svd), ("QR pivoting (basic sol.)", x_qrb),
                    ("numpy pinv", x_pinv), ("numpy lstsq", x_np)):
        log("%-28s %14.10f %14.8f" % (name, residual(A, x, b), np.linalg.norm(x)))
    log()
    log("x_SVD = " + np.array2string(x_svd, precision=6, max_line_width=120))
    log("x_QR  = " + np.array2string(x_qrb, precision=6, max_line_width=120))
    # Ker(A) is spanned by the last right singular vector v_n (sigma_n ~ 0)
    log("||col_1(A) - col_2(A)||_2 = %.1e   (the first two columns are equal)"
        % np.linalg.norm(A[:, 0] - A[:, 1]))
    _, _, Vt = np.linalg.svd(A)
    v = Vt[-1]
    log("v_n (basis of Ker(A)) = " + np.array2string(v, precision=3, max_line_width=120))
    diff = x_qrb - x_svd
    log("||A (x_QR - x_SVD)||_2 = %.3e   (both solve the LS problem)" % np.linalg.norm(A @ diff))
    log("|cos angle(x_QR - x_SVD, v_n)| = %.10f   (difference lies in Ker(A))"
        % (abs(v @ diff) / np.linalg.norm(diff)))
    log("<x_SVD, v_n> = %.3e   (x_SVD is orthogonal to Ker(A), hence minimum norm)" % (x_svd @ v))
    log()
    # forcing QR without pivoting on a rank-deficient matrix
    x_qr_plain = qr_ls(A, b)
    log("Plain thin QR (assumes full rank): ||Ax-b|| = %.4e, ||x|| = %.4e  -> unreliable"
        % (residual(A, x_qr_plain, b), np.linalg.norm(x_qr_plain)))
    log()


# ---------------------------------------------------------------------------
# Dataset 3: a simple dataset with infinitely many LS solutions
# ---------------------------------------------------------------------------
def dataset3():
    log("=" * 78)
    log("DATASET 3: hand-made problem with infinitely many LS solutions")
    log("=" * 78)
    log("Model: y = x0 + x1*C + x2*F  where C is a temperature in Celsius and")
    log("F = 32 + 1.8 C is the same temperature in Fahrenheit (exact linear relation),")
    log("so the columns of A are linearly dependent: col_F = 32 col_1 + 1.8 col_C.")
    C = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    F = 32 + 1.8 * C
    y = np.array([1.2, 2.1, 2.9, 4.2, 4.8, 6.1])  # e.g. some measured quantity
    A = np.column_stack([np.ones_like(C), C, F])
    log("A = [1 | C | F] =")
    for row, yi in zip(A, y):
        log("   [%4.1f %5.1f %5.1f]   y = %.1f" % (row[0], row[1], row[2], yi))
    x_min, r, s = svd_ls(A, y)
    log("singular values: " + np.array2string(s, precision=4) + "  -> rank %d" % r)
    Ap = np.linalg.pinv(A)
    N = np.eye(3) - Ap @ A                   # orthogonal projector onto Ker(A)
    k = np.array([32.0, 1.8, -1.0]); k /= np.linalg.norm(k)  # Ker(A) = span{(32, 1.8, -1)}
    log("Ker(A) = span{(32, 1.8, -1)};  ||A (32,1.8,-1)^T|| = %.2e" % np.linalg.norm(A @ (k)))
    log()
    log("Family of LS solutions x(w) = A^+ y + (I - A^+ A) w:")
    log("%-30s %26s %12s %10s" % ("choice", "x = (x0, x1, x2)", "||Ax-y||", "||x||"))
    choices = [("w = 0 (minimum norm)", np.zeros(3)),
               ("w = (1, 0, 0)", np.array([1.0, 0, 0])),
               ("w = (0, 0, 10)", np.array([0, 0, 10.0])),
               ("w = (-50, 3, 2)", np.array([-50.0, 3, 2]))]
    for name, w in choices:
        x = x_min + N @ w
        log("%-30s (%8.4f, %8.4f, %8.4f) %12.8f %10.4f" % (name, *x, residual(A, x, y), np.linalg.norm(x)))
    # two "natural" solutions: use only Celsius or only Fahrenheit
    xc = np.linalg.lstsq(A[:, :2], y, rcond=None)[0]
    xf = np.linalg.lstsq(A[:, [0, 2]], y, rcond=None)[0]
    xC = np.array([xc[0], xc[1], 0.0]); xF = np.array([xf[0], 0.0, xf[1]])
    log("%-30s (%8.4f, %8.4f, %8.4f) %12.8f %10.4f" % ("only Celsius (x2 = 0)", *xC, residual(A, xC, y), np.linalg.norm(xC)))
    log("%-30s (%8.4f, %8.4f, %8.4f) %12.8f %10.4f" % ("only Fahrenheit (x1 = 0)", *xF, residual(A, xF, y), np.linalg.norm(xF)))
    log("All of them have the same residual; the SVD picks the one of minimum norm.")
    log()


if __name__ == "__main__":
    dataset1()
    dataset2()
    dataset3()
    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("\n".join(OUT) + "\n")
