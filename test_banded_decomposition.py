#!/usr/bin/env python3
"""Correctness tests for banded_decomposition: vs dense linear algebra and vs the generic solver."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys

import numpy as np
from constrained_decomposition_matrices import make_banded_spd, make_banded_basis_coo
from banded_decomposition import BandedObjective, constrained_decomposition_banded
import constrained_decomposition_demo as demo
from constrained_decomposition_core import CholeskyBackend

demo.verbose = False
ok = True


def check(label, err, thr=1e-9):
    global ok
    good = err < thr
    ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {label:<46} {err:.3e}")


print("=" * 74)
print("A. objective / gradient / Hessian-vector vs dense linear algebra")
print("=" * 74)
for n, b, inc in [(20, 1, True), (37, 2, False), (60, 3, True), (61, 4, False)]:
    rng = np.random.default_rng(n)
    A = make_banded_spd(n, b, seed=n, diag_boost=8.0)
    basis = make_banded_basis_coo(n, b, include_diag=inc)
    obj = BandedObjective(A, basis, b)
    m = basis.m
    x = 0.02 * rng.standard_normal(m)

    C = basis.build_C(x)
    M = A - C
    Minv = np.linalg.inv(M)
    print(f" n={n} b={b} diag={inc} m={m}")

    # phi
    phi_ref = -np.linalg.slogdet(M)[1]
    check("phi", abs(obj.phi(x) - phi_ref) / abs(phi_ref))
    # M reconstruction from block storage
    check("M from block storage", np.abs(obj.dense_M(x) - M).max() / np.abs(M).max())
    # gradient
    phi2, g, state = obj.phi_grad(x)
    g_ref = basis.trace_with(Minv)
    check("gradient", np.abs(g - g_ref).max() / max(np.abs(g_ref).max(), 1e-300))
    # Hessian-vector, against the explicit dense Hessian
    Hv = obj.hv_factory(state)
    v = rng.standard_normal(m)
    Dv = basis.build_C(v)
    hv_ref = basis.trace_with(Minv @ Dv @ Minv)
    check("Hessian-vector", np.abs(Hv(v) - hv_ref).max() / np.abs(hv_ref).max())
    # Hessian symmetry / PD (full H by columns)
    H = np.column_stack([Hv(e) for e in np.eye(m)])
    check("H symmetry", np.abs(H - H.T).max() / np.abs(H).max())
    check("H positive definite (min eig > 0)",
          0.0 if np.linalg.eigvalsh(0.5 * (H + H.T)).min() > 0 else 1.0)

print()
print("=" * 74)
print("B. full solve: banded solver vs generic solver, and A = B^-1 + C residual")
print("=" * 74)
for n, b in [(30, 1), (60, 2), (100, 3), (101, 2)]:
    A = make_banded_spd(n, b, seed=n, diag_boost=8.0)
    basis = make_banded_basis_coo(n, b, include_diag=False)

    res = constrained_decomposition_banded(A, basis, b, tol=1e-10, verbose=False)
    B, C = res["B"], res["C"]
    recon = np.linalg.norm(A - (np.linalg.inv(B) + C), "fro") / np.linalg.norm(A, "fro")
    print(f" n={n} b={b}  iters={res['info']['iters']:3d}  hv={res['info']['n_hv']:5d}"
          f"  conv={res['info']['converged']}")
    check("reconstruction A = B^-1 + C", recon)
    # B must lie in S^perp: <D_k, B> = 0 for all k
    check("B in S^perp (max |tr(B D_k)|)",
          float(np.max(np.abs(basis.trace_with(B)))), 1e-7)

    ref = demo.solve_primal(A, basis, method="newton-cg", tol=1e-10,
                            cholesky_backend=CholeskyBackend("banded", bandwidth=b))
    check("x matches generic solver",
          np.abs(res["x"] - ref["x"]).max() / max(np.abs(ref["x"]).max(), 1e-300), 1e-6)
    check("B matches generic solver",
          np.abs(B - ref["B"]).max() / np.abs(ref["B"]).max(), 1e-6)

print()
print("=" * 74)
print("C. band-storage input path (large-n mode) vs the dense-input path")
print("=" * 74)
from constrained_decomposition_matrices import make_banded_spd_bands
from banded_decomposition import BandedObjective as _BO

for n, b in [(20, 1), (37, 2), (60, 3), (61, 4), (100, 5)]:
    A = make_banded_spd(n, b, seed=n, diag_boost=8.0)
    ab = make_banded_spd_bands(n, b, seed=n, diag_boost=8.0)

    # the band storage must describe exactly the same matrix
    Aref = np.zeros((n, n))
    for p in range(b + 1):
        idx = np.arange(n - p)
        Aref[idx + p, idx] = ab[p, :n - p]
        Aref[idx, idx + p] = ab[p, :n - p]
    print(f" n={n} b={b}")
    check("band storage == dense matrix", np.abs(Aref - A).max(), 1e-13)

    basis = make_banded_basis_coo(n, b, include_diag=False)
    od, ob = _BO(A, basis, b), _BO(ab, basis, b, bands=True)
    check("blocks from bands == blocks from dense",
          max(np.abs(od.Ad - ob.Ad).max(), np.abs(od.As - ob.As).max()), 1e-13)

    r1 = constrained_decomposition_banded(A, basis, b, tol=1e-10)
    r2 = constrained_decomposition_banded(ab, basis, b, tol=1e-10, bands=True,
                                          return_dense=False)
    check("solution x identical to the dense-input path",
          np.abs(r1["x"] - r2["x"]).max() / max(np.abs(r1["x"]).max(), 1e-300), 1e-10)
    check("optimality certificate max_k |tr(B D_k)|",
          float(r2["info"]["final_max_abs_trace"]), 1e-7)

print()
print("ALL PASS" if ok else "SOME TESTS FAILED")
sys.exit(0 if ok else 1)
