#!/usr/bin/env python3
"""
scaling_benchmark.py
====================
Runtime-scaling benchmark for the four algebraic decomposition examples of the
paper (Appendix A / Table 2), producing the log-log runtime-vs-n (and vs-m)
plots requested by Referee #2 to validate the per-iteration complexity of
Table 1.

Reuses the existing code base (no solver reimplemented):
  - solvers ............ constrained_decomposition_core (via the demo wrappers)
  - matrix builders .... constrained_decomposition_matrices
  - timing/solve glue .. constrained_decomposition_demo (time_solve, solve_*)

Measurement.  End-to-end wall-clock is  T(n) = (one-time setup + dense B,C
output, ~O(n^2)) + iters * (per-iteration structural cost of Table 1).  For the
banded/group examples the O(n^2) output floor dominates and masks the
per-iteration rate.  We therefore isolate the per-iteration cost by DIFFERENCING:
run the same solve capped at k_lo and k_hi iterations (tol=0 forces exactly k),
so  per_iter = (T(k_hi) - T(k_lo)) / (k_hi - k_lo)  cancels the constant floor,
and  floor = T(k_lo) - k_lo * per_iter  recovers the one-time cost.  No changes
to the core solver are needed.

Examples (matching the paper):
  I   dense A, small fixed S            primal exact-Newton     per-iter Theta(n^3)
  Id  dense A, small fixed S            primal Newton-CG        per-iter Theta(n^3)
  II  dense A, tridiagonal S^perp       dual   Newton-CG        per-iter Theta(n^3)
  III block-exchangeable (r blocks)     block-efficient         per-iter Theta(r^3) (flat in n)
  IV  banded A and S (bandwidth b)      primal Newton-CG        per-iter Theta(n b^2)
  V   circulant A and S (m fixed)       FFT Newton              per-iter Theta(n log n)

Usage (see run_scaling.sh for the cluster):
  python scaling_benchmark.py --mode n    --outdir scaling_outputs
  python scaling_benchmark.py --mode m    --outdir scaling_outputs
  python scaling_benchmark.py --plot-only --outdir scaling_outputs
"""

# --- fix BLAS thread count BEFORE numpy is imported (clean asymptotic slopes) ---
import os
_THREADS = os.environ.get("SCALING_THREADS", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import argparse
import numpy as np
import pandas as pd

# --- reuse existing code base -------------------------------------------------
import constrained_decomposition_demo as demo          # time_solve, solve_primal/_dual/_block_efficient
from constrained_decomposition_matrices import (
    make_random_spd, make_offdiag_pair_basis, make_banded_basis_coo, make_banded_spd,
    make_banded_spd_bands, make_circulant_spd_first_col,
    make_circulant_lag_basis_first_cols,
)
from constrained_decomposition_core import (
    CholeskyBackend, spd_inverse, circulant_eigs_from_first_col,
    circulant_from_first_col, circulant_first_col_from_eigs,
    phi_grad_hess_spd_circulant,
)
from banded_decomposition import constrained_decomposition_banded

demo.verbose = False   # silence per-iteration solver logging during the sweep


def solve_banded(A, basis, b=2, **kwargs):
    """Adapter so the O(n b^2) banded solver matches the solve_fn(A, basis, **kw) API."""
    kwargs.pop("method", None)
    return constrained_decomposition_banded(A, basis, b, **kwargs)


# -----------------------------------------------------------------------------
# Circulant example (Table 1's O(n log n + N_cg (n log n + m n)) row).
#
# The mathematics is already in the core module: when A and every D_k are
# symmetric circulant, M(x) = A - C(x) stays circulant, M = F* diag(mu) F, and
# phi/grad/Hessian are exactly
#     phi = -sum log mu,  g_k = sum_j lam_D[k,j] / mu_j,
#     H_kl = sum_j lam_D[k,j] lam_D[l,j] / mu_j^2,
# which is what constrained_decomposition_core.phi_grad_hess_spd_circulant
# computes.  We call THAT function; nothing about the objective is reimplemented
# here.  What is missing in the core module is an end-to-end DRIVER: the generic
# `constrained_decomposition` (and hence `constrained_decomposition_circulant`)
# runs its line search through `phi_only_spd`, which builds a dense C and takes a
# dense Cholesky -- O(n^3) per backtrack -- and materialises dense B, C, M every
# iteration, so the FFT path never shows through end to end.  The Newton loop
# below is the banded_decomposition.py pattern (same structure as
# `constrained_decomposition_banded`) applied to the FFT evaluator, so the whole
# run is O(n log n) time and O(m n) memory.
# -----------------------------------------------------------------------------
class CirculantFirstColBasis:
    """
    Minimal stand-in for core's CirculantSymBasis.

    `phi_grad_hess_spd_circulant` reads exactly two things off its basis
    argument: `.lam_D` (the m x n array of FFT eigenvalues of the D_k) and
    `.build_C_first_col(x)`.  CirculantSymBasis additionally materialises m
    dense n x n matrices (core, CirculantSymBasis.__init__), i.e. O(m n^2)
    memory, which caps n at a few thousand -- and its `dense_materialize=False`
    branch still allocates one n x n zero matrix and lets SymBasis.__init__
    overwrite self.m with 1.  This class stores only the m first columns and
    their FFTs: O(m n).
    """

    def __init__(self, n, first_cols, name="circulant_lags"):
        self.n = int(n)
        self.name = name
        self._d_first_cols = [np.asarray(v, dtype=float).ravel() for v in first_cols]
        for v in self._d_first_cols:
            if v.size != self.n:
                raise ValueError("each first_col must have length n")
        self.m = len(self._d_first_cols)
        self._D_cols = np.stack(self._d_first_cols)               # (m, n)
        lam = np.stack([circulant_eigs_from_first_col(v) for v in self._d_first_cols])
        if np.max(np.abs(np.imag(lam))) < 1e-10:
            lam = np.real(lam)                    # symmetric D_k => real spectra
        self.lam_D = lam                          # (m, n)
        self.is_circulant = True

    @property
    def d_first_cols(self):
        return self._d_first_cols

    def build_C_first_col(self, x):
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.m:
            raise ValueError("x has wrong length for this basis")
        return x @ self._D_cols                                   # O(m n)

    def build_C(self, x):                          # only for the dense output
        return circulant_from_first_col(self.build_C_first_col(x))


def solve_circulant(a0, basis, tol=1e-10, max_iter=100, newton_damping=1e-12,
                    armijo_alpha=1e-4, backtracking_factor=0.5, max_backtracks=60,
                    initial_step=1.0, return_dense=False, **_ignored):
    """
    Newton on the circulant log-det objective, evaluated entirely by FFT.

    `a0` is the first COLUMN of the circulant SPD matrix A (length n), so A is
    never formed.  Each Newton step costs one order-2 call to
    phi_grad_hess_spd_circulant -- one length-n FFT, O(n) for log det, O(m n) for
    the gradient and O(m^2 n) for the m x m Hessian -- plus one order-1 call
    (one more FFT) per backtracking step.
    With m fixed (see build_example) that is Theta(n log n) per iteration.

    The m x m Newton system is solved directly rather than by CG: Table 1's
    N_cg factor multiplies the same O(n log n + m n) work, and at m = 4 exact
    Newton is the N_cg <= m case, so the exponent in n under test is unchanged.

    Returns the same dict shape as the banded solver: {"x", "info", ...}.
    """
    a0 = np.asarray(a0, dtype=float).ravel()
    n = a0.size
    A_col = a0.reshape(n, 1)          # phi_grad_hess_spd_circulant only reads A[:, 0]
    m = basis.m

    x = np.zeros(m, dtype=float)
    phi, g, H, *_ = phi_grad_hess_spd_circulant(A_col, x, basis, order=2,
                                                return_dense=False)
    total_backtracks = 0
    iters_done = 0
    converged = False

    for it in range(max_iter):
        iters_done = it + 1
        if float(np.max(np.abs(g))) < tol and it > 0:
            converged = True
            break

        lam = newton_damping
        d = None
        for _ in range(10):
            try:
                Lh = np.linalg.cholesky(H + lam * np.eye(m))
                d = np.linalg.solve(Lh.T, np.linalg.solve(Lh, -g))
                break
            except np.linalg.LinAlgError:
                lam = max(10.0 * lam, 1e-12)
        if d is None:
            d = -g
        gTd = float(g @ d)
        if gTd >= 0:
            d = -g
            gTd = float(g @ d)

        t = float(initial_step)
        accepted = False
        slack = 8.0 * np.finfo(float).eps * max(1.0, abs(phi))
        for _ in range(max_backtracks):
            total_backtracks += 1
            x_try = x + t * d
            try:
                phi_try, _, _, *_ = phi_grad_hess_spd_circulant(
                    A_col, x_try, basis, order=1, return_dense=False)
            except np.linalg.LinAlgError:         # M(x_try) not SPD
                t *= backtracking_factor
                continue
            # `slack` is the floating-point resolution of phi (= Theta(n), so it
            # grows with n).  Without it, once the Newton decrement drops below
            # that level the Armijo test compares two numbers that are equal to
            # the last bit and passes or fails by luck; the backtrack count per
            # iteration then jumped between 1 and 6 across sizes and made the
            # differenced per-iteration timing non-monotone in n.  A step
            # accepted through the slack moves x by ~1e-16 of its own size, so it
            # cannot affect the solution.  (Same fix, same constant, as the
            # block-efficient solver's line search in the core module.)
            if phi_try <= phi + armijo_alpha * t * gTd + slack:
                accepted = True
                break
            t *= backtracking_factor
        if not accepted:
            break

        x = x_try
        phi, g, H, *_ = phi_grad_hess_spd_circulant(A_col, x, basis, order=2,
                                                    return_dense=False)

    info = {"iters": iters_done, "backtracks": total_backtracks,
            "converged": converged,
            # g_k = tr(B D_k) exactly, so max|g| IS the optimality certificate
            # "B lies in S^perp"; the identity A = B^{-1} + C holds to FFT
            # roundoff by construction, since B^{-1} = M(x) = A - C(x).
            "final_max_abs_trace": float(np.max(np.abs(g))),
            "used_method": "circulant-fft-newton"}

    out = {"x": x, "info": info}
    if return_dense:                              # O(n^2), diagnostics only
        c0 = basis.build_C_first_col(x)
        lam_M = np.real(circulant_eigs_from_first_col(a0 - c0))
        out["C"] = circulant_from_first_col(c0)
        B = circulant_from_first_col(circulant_first_col_from_eigs(1.0 / lam_M))
        out["B"] = 0.5 * (B + B.T)
    return out


# -----------------------------------------------------------------------------
# Example III construction (block-exchangeable SPD), replicated from the demo's
# __main__ so the block-efficient solver sees the same well-conditioned input.
# -----------------------------------------------------------------------------
def _build_block_group(n, r=5, seed=42):
    base = n // r
    rem = n % r
    sizes = [base] * r
    for i in range(rem):
        sizes[i] += 1
    if rem == 0 and base > 1:               # break perfect symmetry (conditioning)
        sizes[0] += 1
        sizes[-1] -= 1
    blocks, start = [], 0
    for sz in sizes:
        blocks.append(list(range(start, start + sz)))
        start += sz

    max_bs = max(sizes)
    within_val = 0.1 / max(max_bs - 1, 1)
    cross_val = 0.3 / max(n - max_bs, 1)
    diag_mult = [1.0, 1.2, 1.0, 1.2, 1.0]
    A = np.full((n, n), cross_val)           # cross-block value everywhere
    for blk in blocks:                       # override within-block entries
        idx = np.asarray(blk)
        A[np.ix_(idx, idx)] = within_val
    for bi, blk in enumerate(blocks):        # override diagonal (per-block value)
        idx = np.asarray(blk)
        A[idx, idx] = diag_mult[bi % len(diag_mult)]
    active_diag = [(i, i) for i in range(r)]
    all_cross = [(i, j) for i in range(r) for j in range(i + 1, r)]
    inactive = [(0, r - 1), (1, r - 1)]
    active = active_diag + [p for p in all_cross if p not in inactive]
    return A, blocks, active


# -----------------------------------------------------------------------------
# Build (A, basis, solve_fn, solve_kwargs, dims) for an example.  Reused across
# the full and iteration-capped solves so all runs use identical inputs.
# -----------------------------------------------------------------------------
def build_example(example, n, seed, b=2, r=5, m=None):
    if example == "I":                       # dense, small fixed S, exact Newton
        A = make_random_spd(n, seed=seed)
        if m is None:
            pairs = [(0, 1), (1, 2), (2, 3), (0, 3), (5, 7)]
        else:                                # m-sweep: m distinct random off-diag pairs
            rng = np.random.default_rng(1000 + seed)
            seen, pairs = set(), []
            while len(pairs) < m:
                i, j = sorted(int(v) for v in rng.integers(0, n, size=2))
                if i != j and (i, j) not in seen:
                    seen.add((i, j)); pairs.append((i, j))
        basis = make_offdiag_pair_basis(n, pairs=pairs)
        return A, basis, demo.solve_primal, dict(method="newton", auto_newton_cg=False), {"m": len(pairs)}
    if example == "Id":                      # dense, small fixed S, Newton-CG
        # Table 1's first row, O(n^3 + N_cg (n^3 + m n^2)), is the DENSE
        # Newton-CG line, which no other example exercises: Ex. I is exact
        # Newton and Ex. II is the dual.  Same input as Ex. I; the dense (not
        # COO) basis sends `constrained_decomposition` down its explicit-B
        # branch, i.e. one O(n^3) inverse per Newton step plus two dense
        # products per CG step -- exactly the row being validated.
        A = make_random_spd(n, seed=seed)
        pairs = [(0, 1), (1, 2), (2, 3), (0, 3), (5, 7)]     # m = 5, fixed in n
        basis = make_offdiag_pair_basis(n, pairs=pairs)
        # cg_tol is tightened so CG runs its full m steps every time: Table 1's
        # bound carries N_cg as an explicit factor, and letting N_cg vary with n
        # (it did, between 1 and 3) contaminates the measured n-exponent.
        return (A, basis, demo.solve_primal,
                dict(method="newton-cg", auto_newton_cg=False, cg_tol=1e-12),
                {"m": len(pairs)})
    if example == "II":                      # dense, tridiagonal S^perp, dual Newton-CG
        A = make_random_spd(n, seed=seed)
        bp = make_banded_basis_coo(n, b=1, include_diag=True)
        return A, None, demo.solve_dual, dict(basis_perp=bp, method="newton-cg"), {"m_perp": getattr(bp, "m", np.nan)}
    if example == "III":                     # block-exchangeable, block-efficient
        A, blocks, active = _build_block_group(n, r=r, seed=seed)
        return A, None, demo.solve_block_efficient, dict(blocks=blocks, active_blocks=active), {"r": r, "m_G": len(active)}
    if example == "IV":                      # banded A and S, O(n b^2) banded Newton-CG
        A = make_banded_spd(n, b=b, seed=seed, diag_boost=8.0)
        basis = make_banded_basis_coo(n, b=b, include_diag=False)
        return (A, basis, solve_banded, dict(b=b),
                {"b": b, "m": getattr(basis, "m", np.nan)})
    if example == "IVb":                     # banded, LARGE n: band storage end to end
        A = make_banded_spd_bands(n, b=b, seed=seed, diag_boost=8.0)   # (b+1, n), O(n b)
        basis = make_banded_basis_coo(n, b=b, include_diag=False)
        return (A, basis, solve_banded, dict(b=b, bands=True, return_dense=False),
                {"b": b, "m": getattr(basis, "m", np.nan)})
    if example == "IVg":                     # same problem via the GENERIC solver
        A = make_banded_spd(n, b=b, seed=seed, diag_boost=8.0)
        basis = make_banded_basis_coo(n, b=b, include_diag=False)
        return (A, basis, demo.solve_primal,
                dict(method="newton-cg", cholesky_backend=CholeskyBackend("banded", bandwidth=b)),
                {"b": b, "m": getattr(basis, "m", np.nan)})
    if example == "IIIg":                    # same block-invariant instance, GENERIC dense solver
        # Identical A, blocks and active pattern as Example III, but solved by the
        # generic dense primal Newton-CG: the block-constant basis of S^G is
        # materialised as m_G dense n x n matrices and no block reduction is used.
        from constrained_decomposition_core import SymBasis
        A, blocks, active = _build_block_group(n, r=r, seed=seed)
        mats = []
        for (i, j) in active:
            D = np.zeros((n, n), dtype=float)
            I = np.asarray(blocks[i]); J = np.asarray(blocks[j])
            if i == j:
                D[np.ix_(I, I)] = 1.0
                D[I, I] = 0.0                     # zero diagonal
            else:
                D[np.ix_(I, J)] = 1.0
                D[np.ix_(J, I)] = 1.0
            mats.append(D)
        basis = SymBasis(n=n, dense_mats=mats, name=f"block_const_active_m={len(mats)}")
        return (A, basis, demo.solve_primal,
                dict(method="newton-cg", auto_newton_cg=False),
                {"r": r, "m_G": len(mats)})

    if example == "Vg":                      # same circulant instance, GENERIC dense solver
        # Identical A and lag basis as Example V, but both are materialised as
        # dense n x n matrices and solved by the generic dense primal Newton-CG,
        # so no FFT diagonalisation is used.
        from constrained_decomposition_core import SymBasis
        a0 = make_circulant_spd_first_col(n, support=6, seed=seed)
        A = circulant_from_first_col(a0)
        cols = make_circulant_lag_basis_first_cols(n, lags=(1, 2, 3, 5))
        mats = [circulant_from_first_col(c) for c in cols]
        basis = SymBasis(n=n, dense_mats=mats, name=f"circulant_lags_m={len(mats)}")
        return (A, basis, demo.solve_primal,
                dict(method="newton-cg", auto_newton_cg=False),
                {"m": len(mats)})

    if example == "V":                       # circulant A and S, FFT Newton
        # m is FIXED at 4 (the cyclic lags 1, 2, 3, 5) and does NOT grow with n:
        # Table 1's circulant bound is O(n log n + N_cg (n log n + m n)), so only
        # a constant m isolates the n log n term and gives an expected exponent
        # of 1 in n.  A short-support generator keeps A itself O(n) to store, so
        # nothing in the run is quadratic and the sweep can reach n ~ 10^5.
        # A's generator spans lags 0..6, i.e. it covers every basis lag, so all
        # four coordinates of x are genuinely active at the optimum.
        a0 = make_circulant_spd_first_col(n, support=6, seed=seed)
        cols = make_circulant_lag_basis_first_cols(n, lags=(1, 2, 3, 5))
        basis = CirculantFirstColBasis(n, cols)
        # tol matches the other examples (demo's default is 1e-8); the reported
        # certificate max_k |tr(B D_k)| is a sum of n FFT-accurate terms, so its
        # absolute size drifts up with n even though it is ~1e-16 relatively.
        return (a0, basis, solve_circulant, dict(return_dense=False, tol=1e-8),
                {"m": basis.m})
    raise ValueError(f"unknown example {example}")


def _timed(solve_fn, A, basis, kwargs, max_iter=None, tol=None):
    kw = dict(kwargs)
    if max_iter is not None:
        kw["max_iter"] = max_iter
    if tol is not None:
        kw["tol"] = tol
    return demo.time_solve(solve_fn, A, basis, **kw)


# -----------------------------------------------------------------------------
# One data point: full solve (total time + recon + iters), plus two capped
# solves to isolate per-iteration cost and the one-time floor by differencing.
# -----------------------------------------------------------------------------
def measure_point(example, n, seed, b=2, r=5, m=None, k_lo=4, k_hi=12,
                  min_signal=2.0, floor_frac=0.5, max_k=8192, time_budget=180.0):
    """
    One data point.  The per-iteration cost is isolated by differencing two
    iteration-capped solves, but that only works when the DIFFERENCE clears the
    timer noise.  For the cheap examples the true per-iteration cost can be
    microseconds while the one-time floor is seconds, and a fixed k_hi=12 then
    yields a difference dominated by noise (it produced negative times for the
    group-invariant example).  k_hi is therefore raised adaptively until the
    measured difference exceeds `min_signal` seconds, subject to `max_k` and
    `time_budget`.  The achieved signal is recorded so the analysis can flag
    points that never got out of the noise.
    """
    A, basis, solve_fn, kwargs, dims = build_example(example, n, seed, b=b, r=r, m=m)

    # Warm-up, discarded.  The FIRST solve at a given size in a process pays for
    # first-touch page faults on freshly allocated buffers (and a frequency ramp),
    # which for the cheap examples is a factor of ~2: in a 3-seed sweep the seed
    # that happened to run first at each n came out uniformly 2x slower than the
    # other two, purely from measurement order.  One capped throwaway solve
    # touches every buffer the timed runs will use.
    _timed(solve_fn, A, basis, kwargs, max_iter=1, tol=0.0)

    sol, t_full = _timed(solve_fn, A, basis, kwargs)                # natural convergence
    iters = int(sol["info"].get("iters", 0)) or 1
    if "B" in sol:
        B, C = sol["B"], sol["C"]
        recon = float(np.linalg.norm(A - (spd_inverse(B) + C), ord="fro"))
    else:
        # large-n mode: no dense B is formed, so use the optimality certificate
        # max_k |tr(B D_k)| instead, which is exactly "B lies in S^perp".
        recon = float(sol["info"].get("final_max_abs_trace", np.nan))

    _, t_lo = _timed(solve_fn, A, basis, kwargs, max_iter=k_lo, tol=0.0)
    # The differencing assumes the one-time floor is IDENTICAL in both runs.
    # When the floor is large (a dense O(n^3) output) and the per-iteration cost
    # is tiny, a few percent of run-to-run jitter in that floor swamps the
    # signal, which is what corrupted the group-invariant points.  Demand that
    # the signal be a decent fraction of the floor as well as absolutely large.
    min_signal = max(min_signal, floor_frac * t_lo)
    k = int(k_hi)
    while True:
        sol_hi, t_hi = _timed(solve_fn, A, basis, kwargs, max_iter=k, tol=0.0)
        signal = t_hi - t_lo
        if signal >= min_signal or k >= max_k or t_hi >= time_budget:
            break
        per_est = max(signal / max(k - k_lo, 1), 1e-9)
        k_next = max(2 * k, int(k_lo + min_signal / per_est) + 1)
        k = int(min(max_k, k_next))
    k_hi = k
    per_iter = (t_hi - t_lo) / max(k_hi - k_lo, 1)
    floor = max(t_lo - k_lo * per_iter, 0.0)                        # one-time setup + dense output

    # CG iterations, so the N_cg factor in Table 1's Newton-CG rows can be
    # divided out; absent for the exact-Newton and block-efficient paths.
    cg_hi = int(sol_hi["info"].get("cg_iters", 0) or 0)

    rec = {"example": example, "n": int(n), "seed": int(seed),
           "time_total": float(t_full), "iters": iters,
           "time_per_iter": float(per_iter), "time_floor": float(floor),
           "k_lo": int(k_lo), "k_hi": int(k_hi), "signal": float(signal),
           "cg_iters": cg_hi,
           "time_per_cg": (float(per_iter) * max(k_hi, 1) / cg_hi) if cg_hi else np.nan,
           "recon": recon, "threads": int(_THREADS)}
    rec.update(dims)
    return rec


# -----------------------------------------------------------------------------
# Sweep with a resumable CSV cache (incremental save after each point).
# grid entries are (example, n, seed, kwargs) with kwargs in {"b":...}/{"m":...}.
# -----------------------------------------------------------------------------
def _mval(r):
    mm = r.get("m", None)
    if mm is None or (isinstance(mm, float) and np.isnan(mm)):
        return -1
    return int(mm)


def load_shards(outdir, mode):
    """
    Merge every per-phase shard scaling_vs_<mode>__*.csv in outdir (plus a legacy
    un-sharded scaling_vs_<mode>.csv, if present) into one DataFrame.
    Later shards win on duplicate (example, n, seed, m) keys.
    """
    import glob
    paths = sorted(glob.glob(os.path.join(outdir, f"scaling_vs_{mode}__*.csv")))
    legacy = os.path.join(outdir, f"scaling_vs_{mode}.csv")
    if os.path.exists(legacy):
        paths.append(legacy)
    frames = []
    for p in paths:
        try:
            d = pd.read_csv(p)
            if len(d):
                frames.append(d)
        except Exception as exc:
            print(f"  warning: could not read {p}: {exc}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    if "m" not in df:
        df["m"] = np.nan
    df = df.drop_duplicates(subset=["example", "n", "seed", "m"], keep="last")
    print(f"merged {len(paths)} shard(s) -> {len(df)} rows, "
          f"examples {sorted(df['example'].unique())}")
    return df


def sweep(grid, out_csv, k_lo=4, k_hi=12):
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {(r["example"], int(r["n"]), int(r["seed"]), _mval(r)) for r in rows}
    for ex, n, seed, kw in grid:
        mm = kw.get("m", None)
        key = (ex, int(n), int(seed), int(mm) if mm is not None else -1)
        if key in done:
            continue
        rec = measure_point(ex, n, seed, k_lo=k_lo, k_hi=k_hi, **kw)
        rows.append(rec)
        pd.DataFrame(rows).to_csv(out_csv, index=False)            # incremental save
        print(f"[{ex}] n={n:>6} m={rec.get('m', '-')} seed={seed}  "
              f"total={rec['time_total']:8.3f}s  iters={rec['iters']:>3}  "
              f"per_iter={rec['time_per_iter']:9.5f}s  floor={rec['time_floor']:8.4f}s  "
              f"recon={rec['recon']:.1e}", flush=True)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
_LABELS = {"I": "Ex. I: dense, small $S$ (primal Newton)",
           "Id": "Ex. I: dense, small $S$ (primal Newton-CG)",
           "II": "Ex. II: dense, tridiag $S^\\perp$ (dual Newton-CG)",
           "III": "Ex. III: block-invariant (block-efficient)",
           "IV": "Ex. IV: banded, $O(nb^2)$ solver",
           "IVg": "Ex. IV: banded, generic solver",
           "IVb": "Ex. IV: banded, $O(nb^2)$ solver, large $n$",
           "V": "Ex. V: circulant, FFT solver ($m$ fixed)"}
# per-iteration n-slopes claimed by Table 1
_REF_N = {"I": 3, "Id": 3, "II": 3, "III": 0, "IV": 1, "IVg": 0, "IVb": 1, "V": 1}
_COL = {"I": "C0", "Id": "C6", "II": "C1", "III": "C2", "IV": "C3",
        "IVg": "C7", "IVb": "C4", "V": "C5"}
_ORDER = ["I", "Id", "II", "III", "IV", "IVb", "IVg", "V"]


def _fit_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = (x > 0) & (y > 0)
    if good.sum() < 2:
        return np.nan
    half = x[good] >= np.median(x[good])           # fit on the large-size half
    xf, yf = np.log(x[good][half]), np.log(y[good][half])
    return float(np.polyfit(xf, yf, 1)[0]) if len(xf) >= 2 else np.nan


def plot_vs_n(df, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["mathtext.fontset"] = "cm"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))

    # LEFT: per-iteration structural cost (isolated) -- validates Table 1
    ax = axes[0]
    for ex in _ORDER:
        d = df[df["example"] == ex]
        if d.empty:
            continue
        g = d.groupby("n")["time_per_iter"].median().sort_index()
        ns, ts = g.index.values, np.maximum(g.values, 1e-9)
        ax.loglog(ns, ts, "o-", color=_COL[ex], label=_LABELS[ex])
        s = _fit_slope(ns, ts)
        if _REF_N[ex] > 0 and len(ns) >= 2:
            anchor = ts[len(ts) // 2] / (ns[len(ns) // 2] ** _REF_N[ex])
            ax.loglog(ns, anchor * ns ** _REF_N[ex], "--", color=_COL[ex], alpha=0.4)
        ax.annotate(f"{ex}: fit {s:.2f} (Table 1: {_REF_N[ex]})",
                    xy=(ns[-1], ts[-1]), fontsize=7, color=_COL[ex])
    ax.set_xlabel("$n$"); ax.set_ylabel("seconds / iteration")
    ax.set_title("Per-iteration structural cost (Table 1)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # RIGHT: end-to-end runtime and the one-time O(n^2) output floor
    ax = axes[1]
    for ex in _ORDER:
        d = df[df["example"] == ex]
        if d.empty:
            continue
        gt = d.groupby("n")["time_total"].median().sort_index()
        gf = d.groupby("n")["time_floor"].median().sort_index()
        ax.loglog(gt.index.values, gt.values, "o-", color=_COL[ex], label=_LABELS[ex])
        ax.loglog(gf.index.values, gf.values, ":", color=_COL[ex], alpha=0.6)
        s = _fit_slope(gt.index.values, gt.values)
        ax.annotate(f"{ex}: fit {s:.2f}", xy=(gt.index.values[-1], gt.values[-1]),
                    fontsize=7, color=_COL[ex])
    ax.set_xlabel("$n$"); ax.set_ylabel("seconds (total)")
    ax.set_title("End-to-end runtime (solid) and one-time floor (dotted)")
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_pdf)
    print(f"wrote {out_pdf}")


def plot_vs_m(df, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    d = df[(df["example"] == "I") & df["m"].notna()]
    if d.empty:
        print("no m-sweep data; skipping vs-m plot")
        return
    fig, ax = plt.subplots(figsize=(6, 4.7))
    for ycol, style, lab in [("time_per_iter", "o-", "per-iteration"),
                             ("time_total", "s--", "total")]:
        g = d.groupby("m")[ycol].median().sort_index()
        ms, ts = g.index.values, np.maximum(g.values, 1e-9)
        ax.loglog(ms, ts, style, label=f"{lab} (fit slope {_fit_slope(ms, ts):.2f})")
    ax.set_xlabel("$m=\\dim S$"); ax.set_ylabel("seconds")
    ax.set_title("Ex. I (dense exact Newton): runtime vs $m$ at fixed $n$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_pdf)
    print(f"wrote {out_pdf}")


# -----------------------------------------------------------------------------
def _ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Runtime-scaling benchmark (Table 1 validation).")
    ap.add_argument("--mode", choices=["n", "m", "both"], default="n")
    ap.add_argument("--examples", default="I,II,III,IV")
    ap.add_argument("--n-dense", default="250,500,1000,1500,2000,3000",
                    help="n values for the O(n^3) dense examples I, II.")
    ap.add_argument("--n-cheap", default="500,1000,2000,4000,8000",
                    help="n values for the cheap examples III (flat) and IV (banded).")
    ap.add_argument("--n-huge", default="8000,16000,32000,64000,128000",
                    help="n values for Ex. IVb (banded, band storage, no dense output).")
    ap.add_argument("--n-circ", default="1024,2048,4096,8192,16384,32768,65536,131072",
                    help="n values for Ex. V (circulant, FFT). Powers of two keep the "
                         "FFT cost a clean n log n and avoid large-prime blow-ups.")
    ap.add_argument("--n-densecg", default="250,400,600,900,1200",
                    help="n values for Ex. Id (dense Newton-CG). Must stay modest: the "
                         "per-iteration cost is n^3 times the CG count.")
    ap.add_argument("--m-list", default="2,4,8,16,32,64", help="m values for the m-sweep (Ex. I).")
    ap.add_argument("--m-sweep-n", type=int, default=1200, help="fixed n for the m-sweep.")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--bandwidth", type=int, default=2, help="half-bandwidth b for Ex. IV.")
    ap.add_argument("--k-lo", type=int, default=4, help="low iteration cap for differencing.")
    ap.add_argument("--k-hi", type=int, default=12, help="high iteration cap for differencing.")
    ap.add_argument("--outdir", default="scaling_outputs")
    ap.add_argument("--tag", default=None,
                    help="shard name for this phase's CSV (default: the example list). "
                         "Concurrent phases MUST use different tags.")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    # Per-phase SHARD files.  Concurrent phases must not share one CSV: sweep()
    # reads the whole file at start and rewrites it, so two jobs writing the same
    # path race and the slower one's rows are silently clobbered.  Each phase
    # writes its own shard; load_shards() merges them for plotting/analysis.
    tag = args.tag or "-".join(e.strip() for e in args.examples.split(",") if e.strip())
    csv_n = os.path.join(args.outdir, f"scaling_vs_n__{tag}.csv")
    csv_m = os.path.join(args.outdir, f"scaling_vs_m__{tag}.csv")
    seeds = _ints(args.seeds)
    exs = [e.strip() for e in args.examples.split(",") if e.strip()]

    if not args.plot_only and args.mode in ("n", "both"):
        n_dense, n_cheap = _ints(args.n_dense), _ints(args.n_cheap)
        n_huge, n_circ, n_densecg = _ints(args.n_huge), _ints(args.n_circ), _ints(args.n_densecg)
        grid = []
        for ex in exs:
            grid_for_ex = (n_dense if ex in ("I", "II")
                           else n_huge if ex == "IVb"
                           else n_circ if ex == "V"
                           else n_densecg if ex == "Id" else n_cheap)
            for n in grid_for_ex:
                for s in seeds:
                    grid.append((ex, n, s, {"b": args.bandwidth}))
        print(f"== n-sweep: {len(grid)} points x3 solves ==", flush=True)
        sweep(grid, csv_n, k_lo=args.k_lo, k_hi=args.k_hi)

    if not args.plot_only and args.mode in ("m", "both"):
        grid = [("I", args.m_sweep_n, s, {"m": m}) for m in _ints(args.m_list) for s in seeds]
        print(f"== m-sweep: {len(grid)} points x3 solves ==", flush=True)
        sweep(grid, csv_m, k_lo=args.k_lo, k_hi=args.k_hi)

    dfn = load_shards(args.outdir, "n")
    if dfn is not None:
        merged = os.path.join(args.outdir, "scaling_vs_n.csv")
        dfn.to_csv(merged, index=False)                 # merged view, for convenience
        plot_vs_n(dfn, os.path.join(args.outdir, "scaling_vs_n.pdf"))
    dfm = load_shards(args.outdir, "m")
    if dfm is not None:
        dfm.to_csv(os.path.join(args.outdir, "scaling_vs_m.csv"), index=False)
        plot_vs_m(dfm, os.path.join(args.outdir, "scaling_vs_m.pdf"))
