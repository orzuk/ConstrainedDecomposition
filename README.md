# Constrained Decomposition

Algorithms for constrained SPD matrix decomposition: given $A \succ 0$ and linear subspace $S$, find

$$A = B^{-1} + C, \quad B \in S^\perp, \quad C \in S$$

## Features

- **Primal Newton solver** for small constraint subspace $S$
- **Dual Newton solver** for small orthogonal complement $S^\perp$
- **Group-invariant reduction** for symmetric problems
- **Newton-CG with banded structure** for $O(nb^2)$ complexity
- **Bilinear triangular decomposition** $\Lambda = L + U + UAL$ by direct $O(n^3)$ algorithms
- **Finance application**: exponential utility maximization for mixed fBM

## Installation

```bash
# Clone the repository
git clone https://github.com/orzuk/ConstrainedDecomposition.git
cd ConstrainedDecomposition

# (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.8+, NumPy, SciPy, Matplotlib, Pandas

## Quick Start

```bash
# Run demo with all 4 algebraic examples
python constrained_decomposition_demo.py --all --verbose

# Run finance example (mixed fBM, single H value)
python finance_example.py --model mixed_fbm --n 200 --hmin 0.7 --hmax 0.71 --hres 0.01 --alpha 5.0 --strategy both
```

## Reproducing Paper Results

This repository includes all code needed to reproduce the figures and tables in the paper.
Figure and table numbers follow the revised version of the paper. In arXiv v2 the
price-impact example is absent, the scaling figure is Figure 1 and the
block-permutation figure is Figure 2.

| Paper item | Command | Runtime |
|------------|---------|---------|
| Figure 1 (price impact, Example 5.5) | `python price_impact_example.py` | seconds |
| Figure 2 and Table 2 (cost against n), from the saved measurements | `python make_paper_figure.py` | seconds |
| Figure 2 and Table 2, measured again | `scaling_benchmark.py` sweeps below, then `python make_paper_figure.py` | hours |
| Figure 3 (block-permutation invariant decomposition) | `python constrained_decomposition_demo.py --run demo3_block_group --n3 25 --blocks 5 --outdir demo_outputs` | seconds |

### Figure 1: trading with price impact (Example 5.5)

Fractional Gaussian noise covariance with Hurst parameter `H`, cost matrix
`A = nu * tridiag(-1, 2, -1)`, `n = 200`. The script computes the matrix `U` of
the bilinear triangular decomposition `Lambda = L + U + U A L` by the backward
recursion (Algorithm 4.1) and draws the two panels: the gain
`(1/2) log(det S_U / det Lambda)` against `nu`, and the entries `U[j, n]` of the last column of `U`, whose negatives are
the weights of the increments in the position at the last time.

```bash
python price_impact_example.py            # the figure
python price_impact_example.py --check    # also the checks quoted in the example
```

**Output:** `price_impact_outputs/fig_price_impact.pdf` (and a `.png` preview),
and the plotted gains in `price_impact_outputs/price_impact_gain.csv`. With
`--check` the script also prints the range of the pivots of the backward
elimination (Algorithm 4.2) over all plotted pairs and the largest difference
between the two algorithms. **Runtime:** a few seconds; under a minute with
`--check`.

### Figure 3: block-permutation invariant decomposition

Solves one small block-permutation invariant instance (n = 25, r = 5 blocks) and
draws the four heatmaps of the paper's Figure 3: the input `A`, the constraint
component `C` in `S`, the precision `B` in `S^perp`, and the covariance `B^{-1}`.
Red stars mark the block pairs excluded from `S`, on which `C` vanishes; red
circles mark the block pairs on which `B^{-1}` vanishes exactly.

```bash
python constrained_decomposition_demo.py \
    --run demo3_block_group \
    --n3 25 --blocks 5 \
    --outdir demo_outputs
```

**Output:** `demo_outputs/demo3_block_group_n25_color.png` (and a `_gray.png`
companion). This reproduces the published figure pixel for pixel. **Runtime:** a
few seconds.

### Figure 2 and Table 2: per-iteration cost against n

Sweeps each structural setting over a grid of matrix dimensions and isolates the
per-iteration cost by running every solve under two iteration caps and
differencing, so the one-time setup and output costs cancel. Three seeds per
point; the reported value is the median.

```bash
# dense settings (I, Id, II) and the cheap ones (III, IV)
python scaling_benchmark.py --mode n --examples I,Id,II,III,IV \
    --n-dense 250,500,1000,1500,2000,3000 \
    --n-densecg 500,750,1000,1500,2000,3000 \
    --n-cheap 500,1000,2000,4000,8000 \
    --tag main

# band storage and circulant, which reach much larger n
python scaling_benchmark.py --mode n --examples IVb,V \
    --n-huge 4000,8000,16000,32000,64000,128000,256000 \
    --n-circ 2048,4096,8192,16384,32768,65536,131072,262144,524288 \
    --tag large

# Figure 2 and the fitted exponents quoted in Table 2
python make_paper_figure.py
```

Each phase writes its own CSV shard in `scaling_outputs/`; `make_paper_figure.py`
merges them. The measurements behind the paper are saved in
`scaling_outputs/scaling_vs_n.csv`, so `python make_paper_figure.py` alone
redraws the figure and the table without rerunning the sweeps. **Concurrent phases must use different `--tag` values**, since a
shard is read and rewritten whole.

**Output:** `scaling_outputs/fig_scaling_vs_n.pdf`, `scaling_outputs/slope_table.tex`,
and the raw measurements in `scaling_outputs/scaling_vs_n*.csv`.

**Runtime:** hours on a single core, dominated by the dense dual example; the
paper's runs used one core of a compute cluster with 32 GB per job. Pin the BLAS
thread count to one before importing NumPy so the measured slopes reflect the
algorithms rather than threading.

### Additional finance application (not in paper): fractional Brownian motion

Computes the optimal investment value for mixed fractional Brownian motion
`S_t = W_t + alpha * B_t^H` across Hurst parameters `H` in `[0.5, 1)`, comparing
the sum-observation, Markovian and full-information strategies.

```bash
python finance_example.py --model mixed_fbm --n 1000 \
    --hmin 0.5 --hmax 1.0 --hres 0.01 --alpha 5.0 --strategy both --incremental
```

**Runtime:** ~2-4 hours on a standard laptop.

### Running on a Cluster (SLURM)

For large-scale computations:
```bash
# Submit demo job
./run_demo.sh -n 2000 -t 01:00:00

# Run interactively
./run_demo.sh -n 500 -i
```

## Files

| File | Description |
|------|-------------|
| `constrained_decomposition_core.py` | Main solver algorithms (Newton, Newton-CG, dual, block-efficient) |
| `constrained_decomposition_matrices.py` | Matrix construction utilities (SPD, banded, Toeplitz, fBM covariance) |
| `constrained_decomposition_viz.py` | Visualization (heatmaps, block structure plots) |
| `constrained_decomposition_demo.py` | Demo runner for the four algebraic examples |
| `finance_example.py` | Mixed fBM finance application with parallel computation |
| `toeplitz_solver.py` | Specialized Toeplitz solver exploiting 2×2 block structure |
| `banded_decomposition.py` | Banded solver with O(n b^2) Hessian-vector products |
| `scaling_benchmark.py` | Runtime-scaling sweep behind Figure 2 and Table 2 |
| `make_paper_figure.py` | Builds Figure 2 and the fitted-exponent table from the sweep |
| `triangular_decomposition.py` | Bilinear triangular decomposition: backward elimination and its O(n^3) variant |
| `price_impact_example.py` | Example 5.5 and Figure 1: trading with price impact |

## Citation

Y. Dolinsky and O. Zuk, *A Unique Inverse Decomposition of Positive Definite
Matrices under Linear Constraints*, arXiv:2601.18662.
<https://arxiv.org/abs/2601.18662>

```bibtex
@article{dolinsky2026unique,
  title  = {A Unique Inverse Decomposition of Positive Definite Matrices under Linear Constraints},
  author = {Dolinsky, Yan and Zuk, Or},
  year   = {2026},
  eprint = {2601.18662},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA},
  url    = {https://arxiv.org/abs/2601.18662}
}
```
