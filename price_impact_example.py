#!/usr/bin/env python3
"""
price_impact_example.py
=======================
Reproduces the example "Fractional Gaussian noise with a quadratic cost on
trades" of the paper (Section 5.2) and its figure.

    python price_impact_example.py              # the figure, a few seconds
    python price_impact_example.py --check      # also the checks quoted in the text

Setting. The covariance Sigma is that of n consecutive unit increments of a
fractional Brownian motion with Hurst parameter H (a symmetric Toeplitz
matrix), Lambda = Sigma^{-1} is the precision matrix, and the cost matrix is
A = nu * tridiag(-1, 2, -1). The strictly upper triangular matrix U of the
bilinear triangular decomposition Lambda = L + U + U A L is computed by the
backward recursion

    U[k, J] = Lambda[k, J] (I + A[J, J] Lambda[J, J])^{-1} (I + A[J, J] U[J, J]),
    J = {k+1, ..., n},   k = n-1, ..., 1,

which is defined for every positive definite pair (A, Lambda). The optimal
trading strategy is gamma^T = -Z U, and with S_U = Lambda - U - U^T - U A U^T
the gain from trading is (1/2) log(det S_U / det Lambda).

Writes
    <outdir>/fig_price_impact.pdf   vector figure used in the paper
    <outdir>/fig_price_impact.png   raster preview
    <outdir>/price_impact_gain.csv  the gain for every (H, nu) of panel (a)

Panel (a): the gain against nu for several H. Panel (b): the entries U[j, n]
of the last column of U, for H = 0.3; the weight of the increment Z_j in the
position at the last time is -U[j, n].
"""
import argparse
import os

import numpy as np


def fgn_covariance(n, hurst):
    """Covariance of n consecutive unit increments of fractional Brownian motion."""
    k = np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(float)
    return 0.5 * (np.abs(k - 1) ** (2 * hurst) + (k + 1) ** (2 * hurst)
                  - 2 * k ** (2 * hurst))


def second_difference(n):
    """tridiag(-1, 2, -1): the cost sum_k (gamma_k - gamma_{k-1})^2 with zero ends."""
    return 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)


def backward_recursion(A, Lam):
    """The matrix U of the triangular decomposition, for any SPD pair (A, Lam)."""
    n = len(A)
    U = np.zeros((n, n))
    for k in range(n - 2, -1, -1):
        J = slice(k + 1, n)
        I = np.eye(n - k - 1)
        U[k, J] = np.linalg.solve((I + A[J, J] @ Lam[J, J]).T, Lam[J, k]) \
            @ (I + A[J, J] @ U[J, J])
    return U


def gain(A, Lam, U):
    """(1/2) log(det S_U / det Lam), the gain from trading."""
    S = Lam - U - U.T - U @ A @ U.T
    return 0.5 * (np.linalg.slogdet(S)[1] - np.linalg.slogdet(Lam)[1])


def pivots(A, U):
    """Pivots of the backward elimination: pi_k = det(I + U_KK A_KK) / det(I + U_JJ A_JJ)."""
    n = len(A)
    logdet = np.zeros(n)
    sign = np.ones(n)
    for k in range(n - 1):
        K = slice(k, n)
        sign[k], logdet[k] = np.linalg.slogdet(np.eye(n - k) + U[K, K] @ A[K, K])
    return sign[:-1] * sign[1:] * np.exp(logdet[:-1] - logdet[1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=200, help="number of periods (paper: 200)")
    ap.add_argument("--outdir", default="price_impact_outputs")
    ap.add_argument("--check", action="store_true",
                    help="also reproduce the pivot range and the agreement with "
                         "the backward elimination quoted in the paper (slower)")
    args = ap.parse_args()
    n = args.n
    os.makedirs(args.outdir, exist_ok=True)

    hursts = [0.1, 0.3, 0.5, 0.7, 0.9]
    nus = np.logspace(-4, 2, 25)

    # ---- panel (a): the gain for every (H, nu) -------------------------------
    D = second_difference(n)
    gains = np.zeros((len(hursts), len(nus)))
    piv_lo, piv_hi, max_diff = np.inf, -np.inf, 0.0
    for i, h in enumerate(hursts):
        Lam = np.linalg.inv(fgn_covariance(n, h))
        for j, nu in enumerate(nus):
            A = nu * D
            U = backward_recursion(A, Lam)
            gains[i, j] = gain(A, Lam, U)
            if args.check:
                from triangular_decomposition import backward_triangular_elimination_efficient
                p = pivots(A, U)
                piv_lo, piv_hi = min(piv_lo, p.min()), max(piv_hi, p.max())
                U_el = backward_triangular_elimination_efficient(A, Lam)[0]
                max_diff = max(max_diff, np.abs(U_el - U).max())
        hadamard = 0.5 * (np.log(np.diag(Lam)).sum() - np.linalg.slogdet(Lam)[1])
        print(f"H={h:.1f}: gain {gains[i, 0]:.4f} at nu={nus[0]:g}, "
              f"{gains[i, -1]:.5f} at nu={nus[-1]:g}; limit without cost {hadamard:.4f}")
    if args.check:
        print(f"pivots of the backward elimination lie in [{piv_lo:.3g}, {piv_hi:.3g}]")
        print(f"largest entrywise difference between recursion and elimination: {max_diff:.1e}")

    with open(os.path.join(args.outdir, "price_impact_gain.csv"), "w") as f:
        f.write("hurst,nu,gain\n")
        for i, h in enumerate(hursts):
            for j, nu in enumerate(nus):
                f.write(f"{h},{nu:.6g},{gains[i, j]:.10g}\n")

    # ---- figure ---------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif",
                                "mathtext.fontset": "cm", "font.size": 9,
                                "axes.labelsize": 10})
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.45))
    styles = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1))]
    colors = ["#1b4f9c", "#2a9d8f", "#555555", "#e07a1f", "#b0282f"]
    for i, h in enumerate(hursts):
        if h == 0.5:        # independent increments: U = 0 and the gain is zero
            continue
        ax[0].loglog(nus, gains[i], ls=styles[i], color=colors[i], lw=1.5,
                     label=r"$\mathcal{H}=%.1f$" % h)
    ax[0].set_ylim(0.02, 200)
    ax[0].set_xlabel(r"$\nu$")
    ax[0].set_ylabel("gain")
    ax[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left",
                 columnspacing=0.8, handlelength=1.8)
    ax[0].set_title("(a)", fontsize=10)

    # ---- panel (b): weights in the position at the last time, H = 0.3 ---------
    h = 0.3
    m = min(25, n - 1)
    lag = np.arange(1, m + 1)
    Lam = np.linalg.inv(fgn_covariance(n, h))
    ax[1].plot(lag, Lam[-2::-1, -1][:m], "k-", lw=1.3, marker="o", ms=3, label=r"$\nu=0$")
    for nu, c, mk in ((0.1, "#2a9d8f", "s"), (1, "#e07a1f", "^"), (10, "#b0282f", "d")):
        U = backward_recursion(nu * D, Lam)
        ax[1].plot(lag, U[-2::-1, -1][:m], color=c, lw=1.3, marker=mk, ms=3,
                   label=r"$\nu=%g$" % nu)
    ax[1].set_xlabel(r"$n-j$")
    ax[1].set_ylabel(r"$U_{jn}$")
    ax[1].legend(frameon=False, fontsize=8.5)
    ax[1].set_title("(b)", fontsize=10)

    # same look as the scaling figure: faint grid, no top and right spines
    for a in ax:
        a.grid(True, which="major", alpha=0.25, linewidth=0.5)
        a.grid(True, which="minor", alpha=0.12, linewidth=0.4)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout(w_pad=0.6, pad=0.3)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 150})):
        path = os.path.join(args.outdir, "fig_price_impact." + ext)
        fig.savefig(path, **kw)
        print("wrote", path)


if __name__ == "__main__":
    main()
