#!/usr/bin/env python3
"""
banded_decomposition.py
=======================
Structure-exploiting O(n b^2)-per-iteration solver for the BANDED case of the
constrained inverse decomposition  A = B^{-1} + C,  C in S,  B in S^perp cap SPD.

Applies when A has half-bandwidth <= b and every basis matrix D_k is supported
inside that band, so M = A - C(x) stays banded along the whole Newton path.

Why a separate routine.  The generic solver in constrained_decomposition_core is
O(n^2) or worse per iteration even with a banded Cholesky backend, because
  (i)   `phi_only_spd` runs a DENSE Cholesky on every backtracking step,
  (ii)  `SymBasis.build_C` materializes a dense n x n C, and
  (iii) `hessvec_spd_coo_implicit_factory` needs the columns of M^{-1} indexed by
        the union of all basis supports, which for a banded basis is ALL of them,
        so it degenerates to a dense n x n product.
This module keeps every per-iteration quantity in block-tridiagonal storage.

The one new ingredient is the Hessian-vector product.  With M banded and
D = D(v) banded we need the band of the two-sided product

    G = M^{-1} D M^{-1},        (Hv)_k = <D_k, G>.

M^{-1} is dense, so this is not a banded product.  But

    G = - d/dt (M + tD)^{-1} |_{t=0},

so band(G) is the forward-mode directional derivative of the SELECTED INVERSE
band(M^{-1}).  Equivalently G is the off-diagonal block of the inverse of the
2n x 2n banded matrix [[M, -D], [0, M]].  Grouping indices into n/b blocks of
size b makes M block tridiagonal; the block LDL^T factorization and the block
Takahashi (RGF) backward recursion each run in n/b steps of O(b^3) work, i.e.
O(n b^2) total, and propagating derivatives through them costs the same.  The
result is exact, not an approximation.

Verified against dense linear algebra to ~1e-15, with measured slope 1.006 in n
(b=2, n up to 16000) and 1.948 in b (n=4000, b up to 192), matching O(n b^2).

Indices are padded up to a multiple of b and the padded diagonal block is set to
the identity; this decouples the padding (it contributes 0 to log det and is
never touched by the basis) and lets every block be exactly b x b.
"""
import time

import numpy as np

from constrained_decomposition_core import SymBasis, cg_solve


# ===========================================================================
# 1.  block LDL^T with forward derivative
#       M = L D L^T,  L block unit lower bidiagonal (sub-blocks ell_I)
#         d_0   = M_00
#         ell_I = M_{I,I-1} d_{I-1}^{-1}
#         d_I   = M_{II} - ell_I d_{I-1} ell_I^T
#     M is SPD iff every d_I is SPD, and log det M = sum_I log det d_I.
# ===========================================================================
def _block_ldlt(Md, Ms, Dd=None, Ds=None):
    """
    Block LDL^T of a block-tridiagonal SPD matrix given as 3-D arrays
    Md (N,b,b) and Ms (N-1,b,b) (Ms[I] is the block M[I+1, I]).

    If (Dd, Ds) are supplied, also propagates the forward derivative in that
    direction.  Raises np.linalg.LinAlgError if M is not SPD.
    """
    N, b, _ = Md.shape
    want_dot = Dd is not None
    eye = np.eye(b)

    d = np.empty((N, b, b))
    dinv = np.empty((N, b, b))
    ell = np.zeros((N, b, b))
    ddot = np.empty((N, b, b)) if want_dot else None
    elldot = np.zeros((N, b, b)) if want_dot else None
    logdet = 0.0

    for I in range(N):
        if I == 0:
            dI = Md[0].copy()
            dIdot = Dd[0].copy() if want_dot else None
        else:
            dpi = dinv[I - 1]
            ell[I] = Ms[I - 1] @ dpi
            T = ell[I] @ d[I - 1]
            dI = Md[I] - T @ ell[I].T
            if want_dot:
                # d/dt of ell = Msub d^{-1}  is  (Msub_dot - ell d_dot) d^{-1}
                elldot[I] = (Ds[I - 1] - ell[I] @ ddot[I - 1]) @ dpi
                dIdot = (Dd[I]
                         - elldot[I] @ d[I - 1] @ ell[I].T
                         - ell[I] @ ddot[I - 1] @ ell[I].T
                         - T @ elldot[I].T)

        dI = 0.5 * (dI + dI.T)
        Lc = np.linalg.cholesky(dI)              # LinAlgError if not SPD
        logdet += 2.0 * float(np.sum(np.log(np.diag(Lc))))
        Yc = np.linalg.solve(Lc, eye)

        d[I] = dI
        dinv[I] = Yc.T @ Yc                      # symmetric by construction
        if want_dot:
            ddot[I] = 0.5 * (dIdot + dIdot.T)

    return d, dinv, ell, logdet, ddot, elldot


# ===========================================================================
# 2.  block Takahashi / RGF selected inverse, with forward derivative
#       Sig_{N-1,N-1} = d_{N-1}^{-1}
#       Sig_{I+1,I}   = -Sig_{I+1,I+1} ell_{I+1}
#       Sig_{II}      = d_I^{-1} - ell_{I+1}^T Sig_{I+1,I}
# ===========================================================================
def _selected_inverse(d, dinv, ell, ddot=None, elldot=None):
    """
    Band of Sigma = M^{-1} on the block-tridiagonal pattern, as (Sd, Ss).
    With derivative data, also returns (Gd, Gs) for G = M^{-1} D M^{-1}.
    """
    N, b, _ = d.shape
    want_dot = ddot is not None

    Sd = np.empty((N, b, b))
    Ss = np.zeros((max(N - 1, 0), b, b))
    Sddot = np.empty((N, b, b)) if want_dot else None
    Ssdot = np.zeros((max(N - 1, 0), b, b)) if want_dot else None

    Sd[N - 1] = dinv[N - 1]
    if want_dot:
        Sddot[N - 1] = -dinv[N - 1] @ ddot[N - 1] @ dinv[N - 1]

    for I in range(N - 2, -1, -1):
        Ss[I] = -Sd[I + 1] @ ell[I + 1]
        Sd[I] = dinv[I] - ell[I + 1].T @ Ss[I]
        if want_dot:
            Ssdot[I] = -(Sddot[I + 1] @ ell[I + 1] + Sd[I + 1] @ elldot[I + 1])
            Sddot[I] = (-dinv[I] @ ddot[I] @ dinv[I]
                        - elldot[I + 1].T @ Ss[I]
                        - ell[I + 1].T @ Ssdot[I])

    Sd = 0.5 * (Sd + Sd.transpose(0, 2, 1))       # kill O(eps) asymmetry
    if not want_dot:
        return (Sd, Ss), None
    Sddot = 0.5 * (Sddot + Sddot.transpose(0, 2, 1))
    return (Sd, Ss), (-Sddot, -Ssdot)             # G = -d(Sigma)/dt


# ===========================================================================
# 3.  banded objective: phi, gradient and Hessian-vector products in O(n b^2)
# ===========================================================================
def _blocks_from_bands(ab, n, b):
    """
    Block-tridiagonal blocks of a symmetric banded matrix given in lower-band
    storage ab[p, j] = A[j+p, j], p = 0..b.  O(n b) work, no dense n x n array.
    The tail block's padded diagonal is set to the identity.
    """
    N = int(np.ceil(n / b))
    starts = np.arange(N) * b
    Ad = np.zeros((N, b, b))
    As = np.zeros((max(N - 1, 0), b, b))

    for u in range(b):
        for w in range(b):
            p = abs(u - w)
            row = starts + max(u, w)
            col = starts + min(u, w)
            ok = row < n
            Ad[:, u, w] = np.where(ok, ab[p, np.clip(col, 0, n - 1)], 0.0)

    if N * b > n:                                  # padding -> identity
        q = n - starts[-1]
        for t in range(q, b):
            Ad[N - 1, t, t] = 1.0

    for u in range(b):
        for w in range(b):
            p = b + u - w                          # offset of A[s+b+u, s+w]
            if p > b:                              # outside the band
                continue
            row = starts[:N - 1] + b + u
            col = starts[:N - 1] + w
            ok = row < n
            As[:, u, w] = np.where(ok, ab[p, np.clip(col, 0, n - 1)], 0.0)

    return Ad, As


class BandedObjective:
    """
    phi(x) = -log det(A - C(x)) and its derivatives, all in O(n b^2) per call.

    Requires A of half-bandwidth <= b and every D_k supported inside the band.
    After setup no dense n x n array is formed.

    `A` is either a dense (n, n) array or, when bands=True, lower-band storage of
    shape (b+1, n) with A[j+p, j] = A_bands[p, j] (see make_banded_spd_bands).
    The band form keeps setup at O(n b) too, which is what allows large n.
    """

    def __init__(self, A, basis: SymBasis, b, bands=False):
        if not basis.is_sparse_coo():
            raise ValueError("BandedObjective requires a COO basis.")
        A = np.asarray(A, dtype=float)
        b = int(b)
        if bands:
            if A.shape[0] != b + 1:
                raise ValueError(f"band storage must have {b+1} rows, got {A.shape[0]}")
            n = A.shape[1]
        else:
            n = A.shape[0]
            if A.shape != (n, n):
                raise ValueError("A must be square.")
        bw = basis.max_bandwidth()
        if bw > b:
            raise ValueError(f"basis bandwidth {bw} exceeds b={b}")

        self.n, self.b, self.m = n, b, basis.m
        self.basis = basis
        self.N = int(np.ceil(n / b))
        npad = self.N * b

        # --- A in block storage; the padded diagonal is the identity, which
        #     decouples the padding (0 contribution to log det, no basis support)
        if bands:
            self.Ad, self.As = _blocks_from_bands(A, n, b)
        else:
            self.Ad = np.zeros((self.N, b, b))
            self.As = np.zeros((max(self.N - 1, 0), b, b))
            for I in range(self.N):
                s = I * b
                e = min(s + b, n)
                q = e - s
                self.Ad[I, :q, :q] = A[s:e, s:e]
                if q < b:                              # padding -> identity
                    self.Ad[I, q:, q:] = np.eye(b - q)
            for I in range(self.N - 1):
                s = I * b
                e0, e1 = min(s + 2 * b, n), min(s + b, n)
                self.As[I, :max(e0 - s - b, 0), :e1 - s] = A[s + b:e0, s:e1]

        # --- map every COO nonzero (i,j) to a flat slot in block storage -----
        rows = basis._all_rows
        cols = basis._all_cols
        self.vals = basis._all_vals
        self.bidx = basis._basis_idx

        bi, bj = rows // b, cols // b
        if np.any(np.abs(bi.astype(np.int64) - bj.astype(np.int64)) > 1):
            raise ValueError("basis support escapes the block-tridiagonal pattern")

        same = bi == bj                 # inside a diagonal block
        low = bi == bj + 1              # inside a subdiagonal block Ms[bj]
        up = bj == bi + 1               # transpose of subdiagonal block Ms[bi]
        self._same, self._low, self._up = same, low, up

        bb = b * b
        # diagonal-block slots
        self._f_same = (bi[same] * bb + (rows[same] - bi[same] * b) * b
                        + (cols[same] - bi[same] * b))
        # subdiagonal-block slots.  Ms[I] holds M[block I+1, block I].
        self._f_low = (bj[low] * bb + (rows[low] - (bj[low] + 1) * b) * b
                       + (cols[low] - bj[low] * b))
        # an upper entry (i,j) equals Ms[bi][ j - (bi+1)b , i - bi*b ]
        self._f_up = (bi[up] * bb + (cols[up] - (bi[up] + 1) * b) * b
                      + (rows[up] - bi[up] * b))

        self._size_d = self.N * bb
        self._size_s = max(self.N - 1, 0) * bb
        self._out = np.empty(self.vals.shape, dtype=float)

        self.n_phi = self.n_grad = self.n_hv = 0     # counters for benchmarking

    # -- C(x) in block storage, O(nnz) = O(n b) -----------------------------
    # Only `same` and `low` entries are scattered: the block recursion reads the
    # lower subdiagonal block and uses its transpose, so scattering the `up`
    # entries too would double count.
    def _C_blocks(self, x):
        x = np.asarray(x, dtype=float).ravel()
        w = self.vals * x[self.bidx]
        Cd = np.bincount(self._f_same, weights=w[self._same],
                         minlength=self._size_d).reshape(self.N, self.b, self.b)
        if self._size_s:
            Cs = np.bincount(self._f_low, weights=w[self._low],
                             minlength=self._size_s).reshape(self.N - 1, self.b, self.b)
        else:
            Cs = np.zeros((0, self.b, self.b))
        return Cd, Cs

    def _M_blocks(self, x):
        Cd, Cs = self._C_blocks(x)
        return self.Ad - Cd, self.As - Cs

    # -- <D_k, X> for all k, from X in block storage -------------------------
    def _traces(self, Xd, Xs):
        out = self._out
        xd = Xd.reshape(-1)
        out[self._same] = xd[self._f_same]
        if self._size_s:
            xs = Xs.reshape(-1)
            out[self._low] = xs[self._f_low]
            out[self._up] = xs[self._f_up]
        return np.bincount(self.bidx, weights=self.vals * out, minlength=self.m)

    # -- public API ----------------------------------------------------------
    def phi(self, x):
        """-log det(A - C(x)).  Raises LinAlgError if infeasible.  O(n b^2)."""
        self.n_phi += 1
        Md, Ms = self._M_blocks(x)
        return -_block_ldlt(Md, Ms)[3]

    def phi_grad(self, x):
        """(phi, g, state) with g_k = tr(M^{-1} D_k).  O(n b^2)."""
        self.n_grad += 1
        Md, Ms = self._M_blocks(x)
        d, dinv, ell, logdet, _, _ = _block_ldlt(Md, Ms)
        (Sd, Ss), _ = _selected_inverse(d, dinv, ell)
        return -logdet, self._traces(Sd, Ss), (Md, Ms)

    def hv_factory(self, state):
        """
        Closure v -> H v with H_{kl} = tr(M^{-1} D_k M^{-1} D_l).
        Each call costs O(n b^2).  `state` is the (Md, Ms) from phi_grad.
        """
        Md, Ms = state

        def Hv(v):
            self.n_hv += 1
            Dd, Ds = self._C_blocks(v)
            d, dinv, ell, _, ddot, elldot = _block_ldlt(Md, Ms, Dd, Ds)
            _, (Gd, Gs) = _selected_inverse(d, dinv, ell, ddot, elldot)
            return self._traces(Gd, Gs)

        return Hv

    # -- dense reconstruction, one-time O(n^3); only for reporting B, C -------
    def dense_M(self, x):
        n, b = self.n, self.b
        Md, Ms = self._M_blocks(x)
        Mp = np.zeros((self.N * b, self.N * b))
        for I in range(self.N):
            s = I * b
            Mp[s:s + b, s:s + b] = Md[I]
        for I in range(self.N - 1):
            s = I * b
            Mp[s + b:s + 2 * b, s:s + b] = Ms[I]
            Mp[s:s + b, s + b:s + 2 * b] = Ms[I].T
        return Mp[:n, :n]


# ===========================================================================
# 4.  Newton-CG driver, O(n b^2) per iteration
# ===========================================================================
def constrained_decomposition_banded(A, basis: SymBasis, b, tol=1e-8, max_iter=100,
                                     cg_tol=1e-6, cg_max_iter=200, newton_damping=0.0,
                                     armijo_alpha=1e-4, backtracking_factor=0.5,
                                     max_backtracks=60, initial_step=1.0,
                                     x_init=None, bands=False, return_dense=True,
                                     verbose=False):
    """
    Solve A = B^{-1} + C with C = C(x) in S, using Newton-CG entirely in banded
    arithmetic: O(n b^2) per objective evaluation and per CG iteration.

    `A` is dense (n, n), or lower-band storage (b+1, n) when bands=True.

    Returns a dict with the same keys as the generic solver's output
    ("x", "B", "C", "info"); B and C are dense and are formed ONCE at the end
    (O(n^3) / O(n^2)), which is a one-time cost outside the iteration loop.
    Pass return_dense=False to skip it: the whole run is then O(n b^2) in time
    and O(n b) in memory, which is what allows large n.  The optimality
    certificate info["final_max_abs_trace"] = max_k |tr(B D_k)| is still
    reported, and it is exactly the statement that B lies in S^perp.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[1] if bands else A.shape[0]
    obj = BandedObjective(A, basis, b, bands=bands)
    m = basis.m

    x = np.zeros(m) if x_init is None else np.asarray(x_init, dtype=float).ravel().copy()
    if x.shape != (m,):
        raise ValueError("x_init has wrong shape")

    phi, g, state = obj.phi_grad(x)
    total_backtracks = 0
    iters_done = 0
    converged = False
    t0 = time.perf_counter()

    for it in range(max_iter):
        iters_done = it + 1
        max_abs_g = float(np.max(np.abs(g))) if g.size else 0.0
        if verbose:
            print(f"  [banded] iter {it:4d}  phi={phi: .6e}  max|g|={max_abs_g: .3e}"
                  f"  t={time.perf_counter() - t0: .3e}")
        if max_abs_g < tol and it > 0:
            converged = True
            break

        Hv = obj.hv_factory(state)
        lam = max(newton_damping, 0.0)
        mv = (lambda v: Hv(v) + lam * np.asarray(v, dtype=float)) if lam > 0 else Hv
        d, _ = cg_solve(mv, -g, tol=cg_tol, max_iter=min(cg_max_iter, max(10, m)))

        gTd = float(g @ d)
        if gTd >= 0:                      # not a descent direction; fall back
            d = -g
            gTd = float(g @ d)

        t = float(initial_step)
        accepted = False
        for _ in range(max_backtracks):
            total_backtracks += 1
            x_try = x + t * d
            try:
                phi_try = obj.phi(x_try)
            except np.linalg.LinAlgError:
                t *= backtracking_factor
                continue
            if phi_try <= phi + armijo_alpha * t * gTd:
                accepted = True
                break
            t *= backtracking_factor
        if not accepted:
            break

        x = x_try
        phi, g, state = obj.phi_grad(x)

    info = {"iters": iters_done, "backtracks": total_backtracks,
            "converged": converged, "final_max_abs_trace": float(np.max(np.abs(g))),
            "used_method": "banded-newton-cg", "n_phi": obj.n_phi,
            "n_grad": obj.n_grad, "n_hv": obj.n_hv}

    out = {"x": x, "info": info, "obj": obj}
    if return_dense:
        M = obj.dense_M(x)
        Lc = np.linalg.cholesky(M)
        Y = np.linalg.solve(Lc, np.eye(n))
        B = Y.T @ Y
        out["B"] = 0.5 * (B + B.T)
        out["C"] = basis.build_C(x)
    return out
