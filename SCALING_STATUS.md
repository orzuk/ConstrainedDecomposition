# Scaling benchmark + banded-Hv complexity — status & handoff

**Updated:** 2026-07-26 (Steps 1 and 2 DONE; Step 3 running).
Context for the SIMAX paper revision (Referee #2 asked for scaling plots).
Companion to the paper repo's `SESSION_HANDOFF.md`.

---

## 1. What Referee #2 asked (verbatim)

From `.../Revision/2_reviewer_attachment_1_1780491583.tex` (line 78):

> "…to substantiate the theoretical asymptotic complexity claims made in
> Section 3, the authors should expand upon the single-point empirical
> validation (`n=2000`) currently presented in Appendix A. Specifically,
> incorporating comprehensive scaling experiments — **such as log-log plots of
> runtime versus matrix dimension `n` or subspace dimension `m`** — would
> robustly validate the achieved structural speedups…"

## 2. RESOLVED: the banded per-iteration complexity is O(n b^2)

**Table 1's banded row is correct as written. Do not weaken it to `nb^3`.**

The Hessian-vector product needs the band of the TWO-SIDED product

    G = M^{-1} D(v) M^{-1},        (Hv)_k = <D_k, G>,

with `M` banded SPD (half-bandwidth `b`) and `D(v)` banded. `M^{-1}` is dense
and appears twice, so this is not a banded product. The resolution:

    G = - d/dt (M + tD)^{-1} |_{t=0},

so `band(G)` is the forward-mode directional derivative of the SELECTED INVERSE
`band(M^{-1})`. Equivalently, `G` is the off-diagonal block of the inverse of
the `2n x 2n` banded matrix `[[M, -D], [0, M]]`, so it is a selected-inversion
problem on a banded matrix of size `2n` and bandwidth `O(b)`.

Concretely: group the indices into `N = n/b` blocks of size `b`, which makes `M`
**block tridiagonal** (the standard quasiseparable form). Then

- block `LDL^T`: `N` steps of `O(b^3)`   → `O(n b^2)`
- block Takahashi / RGF backward recursion: `N` steps of `O(b^3)` → `O(n b^2)`
- forward-mode derivatives through both: same loop structure, same cost

and the result is **exact**, not an approximation. The gradient
`tr(M^{-1} D_k)` falls out of the same selected inverse for free.

**Verified numerically** (`banded_decomposition.py`, and the standalone kernel
timings): agreement with dense linear algebra to `~1e-15`; measured
**slope 1.006 in `n`** (`b=2`, `n` up to 16000) and **slope 1.948 in `b`**
(`n=4000`, `b` up to 192). Both match `O(n b^2)`.

## 3. The original root-cause diagnosis was INCOMPLETE

The earlier session blamed only `hessvec_spd_coo_implicit_factory`
(`core.py:1164`). That is a real bottleneck, but fixing it alone would NOT have
produced the `O(n b^2)` slope. **Three** per-iteration costs are `O(n^2)` or
worse in the generic path:

1. **`phi_only_spd` (`core.py:1122`)** runs a **dense `np.linalg.cholesky`,
   `O(n^3)`, on every backtracking step**, and never receives
   `cholesky_backend` (the call site passes only `(A, x_try, basis)`). For the
   banded example this is the single largest per-iteration cost.
2. **`SymBasis.build_C` (`core.py:215`)** allocates a **dense `n x n`** `C`, so
   `M = A - C(x)` is `O(n^2)` per gradient evaluation, redone every iteration.
3. **`hessvec_spd_coo_implicit_factory` (`core.py:1164`)** takes
   `I = required_indices_rows_cols()`, the union of row/col indices touched by
   ANY `D_k`. For a banded basis that is **every** index, so `r = n`,
   `Z` becomes the full dense `M^{-1}`, and `G = Z^T Y` costs `O(n^3)`.

The banded **Cholesky** itself was already fine (`cholesky_banded` `core.py:521`).

## 4. NEW: `banded_decomposition.py`

A dedicated `O(n b^2)`-per-iteration solver, added as a separate module rather
than by patching the shared generic path (which would put the validated
dense/dual/group-invariant paths at risk). This matches the repo's existing
structure, which already has per-structure routines:
`constrained_decomposition_block_efficient` (`core.py:3095`) for the
group-invariant case and `toeplitz_solver.py` for the circulant case.

Contents:
- `_block_ldlt` — block `LDL^T` of a block-tridiagonal SPD matrix, with optional
  forward derivative. Gives `log det` and the SPD feasibility check.
- `_selected_inverse` — block Takahashi / RGF backward recursion, with optional
  forward derivative. Returns `band(M^{-1})` and `band(M^{-1} D M^{-1})`.
- `BandedObjective` — `phi`, `phi_grad`, `hv_factory`; everything in block
  storage, no dense `n x n` array after setup. Indices are padded to a multiple
  of `b` with an identity diagonal block, which decouples the padding.
- `constrained_decomposition_banded` — Newton-CG driver with backtracking.
  Returns `{"x", "B", "C", "info"}` like the generic solver; `B`/`C` are dense
  and formed ONCE at the end (a one-time cost outside the loop, which the
  benchmark's differencing removes). `return_dense=False` skips it.

**Correctness** (`test_banded_decomposition.py`, all pass):

| check | error |
|---|---|
| phi / gradient / Hessian-vector vs dense | `<= 6e-16` |
| Hessian symmetry and positive definiteness | pass |
| reconstruction `A = B^-1 + C` | `~1.5e-16` |
| `B` in `S^perp` | `<= 1e-13` |
| `x`, `B` vs the generic solver | `<= 1.5e-14` |

**Measured per-iteration cost, new vs generic** (`b=2`, 1 thread):

| n | new | generic | speedup |
|---|---|---|---|
| 500 | 52 ms | 77 ms | 1.5x |
| 1000 | 114 ms | 291 ms | 2.5x |
| 2000 | 182 ms | 2282 ms | 12.6x |
| 4000 | 374 ms | 16119 ms | 43.1x |

fitted **slope 0.917** (theory 1) versus the generic path's **2.612**.

## 5. Benchmark wiring

`scaling_benchmark.py` now has:
- example **`IV`** = the banded problem solved by `constrained_decomposition_banded`
  (via the `solve_banded` adapter), i.e. the `O(n b^2)` curve;
- example **`IVg`** = the SAME problem solved by the generic path, kept as a
  before/after reference curve. `_REF_N["IVg"] = 0` so no theory line is drawn
  for it (it makes no Table 1 claim).

Measurement method unchanged (iteration-count differencing): wall clock is
`T(n) = one_time_floor + iters * per_iter`, so running the same solve capped at
`k_lo` and `k_hi` iterations (`tol=0.0` forces exactly `k`) gives
`per_iter = (T(k_hi) - T(k_lo)) / (k_hi - k_lo)` and
`floor = T(k_lo) - k_lo * per_iter`.

## 6. Remaining

- **Step 3 (running):** full sweep over I, II, III, IV, IVg plus the `m`-sweep,
  producing `scaling_vs_n.pdf` / `scaling_vs_m.pdf`. Numbers above are from
  local single-seed runs; the sweep uses 2 seeds and a wider grid.
- Optionally wire the circulant/Toeplitz path (`phi_grad_hess_spd_circulant`
  `core.py:1335`) in as a fifth validated curve.
- The generic path still has the three defects in section 3. They are now
  documented and bypassed for the banded case, not fixed in place.

## 7. How to run

```bash
python3 test_banded_decomposition.py                      # correctness
python3 scaling_benchmark.py --mode n --examples I,II,III,IV --outdir scaling_outputs
python3 scaling_benchmark.py --mode n --examples IVg --n-cheap 500,1000,2000,4000 --outdir scaling_outputs
python3 scaling_benchmark.py --mode m --outdir scaling_outputs
# cluster: sbatch run_scaling.sh   (resumable from the CSV cache)
```

## 8. Key `file:line` index (constrained_decomposition_core.py)

- `constrained_decomposition` (primal) : 1804; Newton-CG loop ~1943; Hv branch
  ~2002; dense output floor (`B = solve(factor, I)`) ~2095.
- `phi_only_spd` : 1122 (**dense Cholesky in the line search**).
- `SymBasis.build_C` : 215 (**dense `n x n` C**).
- `hessvec_spd_coo_implicit_factory` : 1164 (**degenerates to dense for banded**).
- `cholesky_banded` : 521 ; `solve_chol_banded_multi_rhs` : 533.
- `phi_grad_hess_spd_circulant` : 1335 (Toeplitz/FFT).
- `constrained_decomposition_dual` / `_phi_grad_hess_dual` : ~2180.
- `constrained_decomposition_group_invariant` : 2920 ;
  `constrained_decomposition_block_efficient` : 3095.
- builders (`constrained_decomposition_matrices.py`): `make_random_spd`:93,
  `make_banded_spd`:99, `make_banded_basis_coo`:146, `make_offdiag_pair_basis`:116.
