# Scaling benchmark + banded-Hv complexity — status & handoff

**Written:** 2026-07-25. Context for the SIMAX paper revision (Referee #2 asked
for scaling plots). Companion to the paper repo's `SESSION_HANDOFF.md`.

---

## 1. What Referee #2 asked (verbatim)

From `.../Revision/2_reviewer_attachment_1_1780491583.tex` (line 78):

> "…to substantiate the theoretical asymptotic complexity claims made in
> Section 3, the authors should expand upon the single-point empirical
> validation (`n=2000`) currently presented in Appendix A. Specifically,
> incorporating comprehensive scaling experiments — **such as log-log plots of
> runtime versus matrix dimension `n` or subspace dimension `m`** — would
> robustly validate the achieved structural speedups…"

## 2. New files (UNTRACKED — commit if keeping)

- **`scaling_benchmark.py`** — sweeps `n` (and `m`), times the four algebraic
  examples, writes `scaling_outputs/*.csv` + `*.pdf`. Reuses the demo's
  `solve_primal/_dual/_block_efficient` + `time_solve` and the matrix builders;
  **no solver reimplemented.**
- **`run_scaling.sh`** — SLURM script for HUJI (uses the `run_demo.sh` paths:
  `WORKDIR=/sci/labs/orzuk/orzuk/github/ConstrainedDecomposition`,
  `VENV=/sci/labs/orzuk/orzuk/my-python-venv`). `sbatch run_scaling.sh`; resumable
  from the CSV cache; threads pinned to 1 for clean slopes.

### Measurement method (differencing — key idea)
Wall-clock `T(n) = one_time_floor + iters·per_iter`, where `one_time_floor`
(setup + dense `n×n` `B,C` output) is `O(n²)` and masks the per-iteration rate.
To isolate per-iteration: run the SAME solve capped at `k_lo` and `k_hi`
iterations (`tol=0.0` forces exactly `k`), then
`per_iter = (T(k_hi)−T(k_lo))/(k_hi−k_lo)` and
`floor = T(k_lo) − k_lo·per_iter`. Verified: `tol=0` forces exact `k`; dense
examples return slope ~3 (sanity ✓). **No core-solver edits needed.**

## 3. FINDINGS (single-seed local smoke test, `n ≤ 2000`, preliminary)

| Example | solver path | per-iter slope | Table 1 says | verdict |
|---|---|---|---|---|
| I dense, small S | primal exact-Newton | ~3 | 3 | ✅ |
| II dense, tridiag S⊥ | dual Newton-CG | ~3 | 3 | ✅ |
| III group-invariant | `block_efficient` | ~flat (noisy) | 0 (`O(r³)`) | ✅ |
| **IV banded** | primal Newton-CG | **~2.3** | **1 (`O(nb²)`)** | ❌ |

## 4. ROOT-CAUSE DIAGNOSIS of the banded failure (exact pointers)

Path: `constrained_decomposition_demo.solve_primal` → `constrained_decomposition`
(`constrained_decomposition_core.py:1804`, method `newton-cg`) →
**`hessvec_spd_coo_implicit_factory` (`core.py:1164`)**.

That factory's efficiency hinges on:
```python
I = basis.required_indices_rows_cols()   # union of row/col indices touched by ANY D_k
r = I.size
Z = cholesky_backend.solve(factor, np.eye(n)[:, I])   # Z = B[:, I]
# per Hv:  Y = Dv @ Z (n×r);  G = Z.T @ Y (r×r);  trace_from_small_G(G)
```
- For a **small-support** basis (Ex I: a few off-diag pairs) `r≈10` → cheap. ✅
- For the **banded** basis, in-band constraints touch **every** index →
  `I = {0..n−1}` → `r = n` → `Z` = the **full dense `M⁻¹`**, and `G = Zᵀ Y` is an
  `(n×n)·(n×n)` product = **`O(n³)`**. So the "implicit/structure-exploiting"
  path **degenerates to dense** for banded.
- The banded **Cholesky** IS used (`cholesky_banded` `core.py:521`,
  `solve_chol_banded_multi_rhs:533`) → factorization is `O(nb²)`. It is only the
  **Hessian-vector product** that is not banded-aware.

### Which special cases the repo DOES handle efficiently
- **Group-invariant:** `constrained_decomposition_block_efficient` (`core.py:3095`)
  — genuinely `O(r³)`, block space. ✅
- **Toeplitz/circulant:** `phi_grad_hess_spd_circulant` (`core.py:1335`) +
  `CirculantSymBasis` + the whole `toeplitz_solver.py` (FFT). ✅ (NOT one of the
  four demo examples — would need wiring into the benchmark to plot.)
- **Dual:** `_phi_grad_hess_dual` (`core.py:2180`) / `constrained_decomposition_dual`.
- **Banded:** banded Cholesky ✅, banded **Hessian-vector ❌** (generic dense).

## 5. THE THEORY QUESTION (do this FIRST — Step 1)

The banded Hv is a **two-sided** quantity:
`(Hv)_k = tr(M⁻¹ D_k M⁻¹ D(v)) = ⟨D_k, G⟩`, `G = M⁻¹ D(v) M⁻¹`, need `band(G)`.
- Gradient `tr(M⁻¹ D_k)` needs only `band(M⁻¹)` → `O(nb²)` (selected inverse). Easy.
- `band(M⁻¹ D(v) M⁻¹)` is a two-sided banded-inverse product; naive `O(n²)`
  (because `M⁻¹` is dense and appears twice). **This is the missing ingredient.**
- **Achievable?** `M⁻¹` of banded `M` is **quasiseparable** (off-band blocks rank
  ≤ b). So `band(M⁻¹ D M⁻¹)` should be computable in `O(nb²)`–`O(nb³)` via
  quasiseparable/semiseparable arithmetic (Vandebril–Van Barel–Mastronardi — and
  Vandebril is the AE). **Derive the exact exponent (b² vs b³)** before finalizing
  Table 1's banded/Toeplitz rows — this is the same "is the 2nd-order term really
  that cheap?" issue R2 already caught in the dense rows.

## 6. PLAN (agreed with Or)

Or wants Table 1 to state the **algorithm's** complexity (favorable, kept) AND to
improve the implementation to match, so the scaling plot validates it.

- **Step 1** — derive the exact banded Hessian-vector complexity (`nb²` vs `nb³`)
  from the quasiseparable structure; confirm/adjust Table 1's banded (& Toeplitz)
  exponents. ~1–2h of analysis. *(session stopped here)*
- **Step 2** — implement a two-sided banded/quasiseparable Hv in `core.py`
  (build on `cholesky_banded` + the selected-inverse machinery; likely a few
  focused functions — the two-sided product `band(M⁻¹ D M⁻¹)` is the new part).
- **Step 3** — re-run `scaling_benchmark.py`; banded should now show the correct
  slope, validating Table 1. Optionally wire in the circulant/Toeplitz path for a
  fourth validated curve.

## 7. How to run the benchmark (HUJI)

```bash
# copy scaling_benchmark.py + run_scaling.sh into the repo on HUJI, then:
sbatch run_scaling.sh                 # resumable; outputs -> scaling_outputs/
squeue -u $USER ; tail -f scaling_<jobid>.out
# quick local smoke:
python scaling_benchmark.py --mode n --n-dense 200,400 --n-cheap 400,800 --seeds 0 --outdir /tmp/sc
```
⚠️ Do NOT put the banded curve in the paper until Step 2 is done — as-is it shows
`~n²` and would contradict Table 1's `O(nb²)`.

## 8. Key `file:line` index (constrained_decomposition_core.py)

- `constrained_decomposition` (primal) : 1804; Newton-CG loop ~1943; Hv branch
  ~2002; **dense output floor** (`B = solve(factor, I)`) ~2095.
- `hessvec_spd_coo_implicit_factory` : **1164** (banded bottleneck).
- `cholesky_banded` : 521 ; `solve_chol_banded_multi_rhs` : 533.
- `phi_grad_hess_spd_circulant` : 1335 (Toeplitz/FFT).
- `constrained_decomposition_dual` / `_phi_grad_hess_dual` : ~2180.
- `constrained_decomposition_group_invariant` : 2920 ;
  `constrained_decomposition_block_efficient` : 3095.
- builders (`constrained_decomposition_matrices.py`): `make_random_spd`:93,
  `make_banded_spd`:99, `make_banded_basis_coo`:146, `make_offdiag_pair_basis`:116.
