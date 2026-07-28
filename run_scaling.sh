#!/bin/bash
#SBATCH --job-name=cd_scaling
#SBATCH --output=scaling_%x_%j.out
#SBATCH --error=scaling_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=1
#
# Runtime-scaling benchmark for the algebraic examples (Referee #2).
# Produces log-log runtime-vs-n and vs-m plots that validate Table 1.
#
# The phases are INDEPENDENT and each writes its own CSV shard, so submit them
# as separate jobs and they run in parallel:
#
#   sbatch --job-name=main    run_scaling.sh main     # Ex. I, II, III, IV
#   sbatch --job-name=huge    run_scaling.sh huge     # Ex. IVb: banded to n = 2.6e5
#   sbatch --job-name=gen     run_scaling.sh gen      # Ex. IVg: generic solver (before/after)
#   sbatch --job-name=circ    run_scaling.sh circ     # Ex. V:  circulant FFT, to n = 5.2e5
#   sbatch --job-name=densecg run_scaling.sh densecg  # Ex. Id: dense primal Newton-CG
#   sbatch --job-name=msw     run_scaling.sh m        # the m-sweep
#   sbatch --job-name=plot    run_scaling.sh plot     # after the others finish
#
# Monitor:   squeue -u $USER ; tail -f scaling_<name>_<jobid>.out
# Resumable: re-submitting continues from the CSV cache in scaling_outputs/.
# Each phase writes its OWN shard scaling_vs_n__<tag>.csv, so phases can run
# concurrently without clobbering one another; the plot phase merges all shards.
#
# Phase notes:
#   main - Ex. I and II are dense O(n^3); n=3000 is the slow point.
#   huge - Ex. IVb uses BAND storage end to end and skips the dense B output, so
#          it is O(n b^2) time and O(n b) memory. This is the curve that shows
#          the O(n b^2) claim over ~1.5 decades instead of ~1.
#   gen  - the OLD generic path on the same banded problem, kept only as the
#          "before" curve. It is ~n^2.6 per iteration, so keep its n grid small
#          or it will dominate the whole benchmark.
#   circ - Ex. V, Table 1's circulant row O(n log n + N_cg (n log n + m n)).
#          m is FIXED at 4, so the expected exponent in n is 1. Everything is
#          FFT + O(m n) vectors, so the whole phase costs minutes, not hours,
#          and the n grid is powers of two (clean FFT sizes).
#   densecg - Ex. Id, Table 1's FIRST row O(n^3 + N_cg (n^3 + m n^2)), which no
#          other phase exercises (Ex. I is exact Newton, Ex. II is the dual).
#          Per-iteration cost is n^3 times the CG count, so the grid must stay
#          modest and k_lo/k_hi are lowered to 2/8.

PHASE="${1:-main}"

# --- HUJI cluster paths (same as run_demo.sh; edit if your setup differs) ---
# Both are overridable from the environment, which matters when the lab share
# is out of quota: CD_WORKDIR=$HOME/ConstrainedDecomposition sbatch run_scaling.sh <phase>
VENV="${CD_VENV:-/sci/labs/orzuk/orzuk/my-python-venv/bin/activate}"
WORKDIR="${CD_WORKDIR:-/sci/labs/orzuk/orzuk/github/ConstrainedDecomposition}"

# Diagnostics FIRST, and no `set -e` until after the environment is resolved.
# A previous version sourced the venv before echoing anything and ran under
# `set -e`, so a missing venv killed the job with no output at all.
echo "host=$(hostname)  phase=$PHASE  start=$(date)"
echo "pwd=$(pwd)"

if [ -d "$WORKDIR" ]; then
    cd "$WORKDIR" || { echo "FATAL: cannot cd to $WORKDIR"; exit 1; }
else
    SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    echo "WARNING: $WORKDIR not found -- using the script's own directory $SELF_DIR"
    cd "$SELF_DIR" || { echo "FATAL: cannot cd to $SELF_DIR"; exit 1; }
fi
echo "workdir=$(pwd)"

# --- resolve a python that actually exists -------------------------------
# In a non-interactive SLURM job conda's `base` is usually NOT initialised, so
# bare `python` may not be on PATH even though it works in a login shell.
if [ -f "$VENV" ]; then
    echo "activating venv: $VENV"
    # shellcheck disable=SC1090
    source "$VENV"
else
    echo "WARNING: venv not found at $VENV -- falling back to system python"
fi

PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then
    echo "FATAL: no python3/python on PATH. PATH=$PATH"; exit 1
fi
echo "python=$PY  ($($PY --version 2>&1))"

# --- preflight: fail loudly here rather than silently later --------------
if ! $PY -c "import numpy, pandas, scipy, matplotlib" 2>&1; then
    echo "FATAL: missing a required package in $PY"; exit 1
fi
if ! $PY -c "import banded_decomposition, scaling_benchmark" 2>&1; then
    echo "FATAL: cannot import the benchmark modules from $(pwd)"
    echo "       (did you git pull? banded_decomposition.py must be present)"
    exit 1
fi
echo "preflight OK"

# --- single-threaded BLAS => clean asymptotic slopes (fixed thread count) ---
export SCALING_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

set -e
OUT=scaling_outputs
mkdir -p "$OUT"

case "$PHASE" in
  main)
    "$PY" scaling_benchmark.py --mode n --examples I,II,III,IV --tag main \
        --n-dense 250,500,1000,1500,2000,3000 \
        --n-cheap 500,1000,2000,4000,8000 \
        --seeds 0,1,2 --bandwidth 2 --outdir "$OUT"
    ;;
  huge)
    "$PY" scaling_benchmark.py --mode n --examples IVb --tag huge \
        --n-huge 4000,8000,16000,32000,64000,128000,256000 \
        --seeds 0,1,2 --bandwidth 2 --outdir "$OUT"
    ;;
  gen)
    "$PY" scaling_benchmark.py --mode n --examples IVg --tag gen \
        --n-cheap 500,1000,2000,4000 \
        --seeds 0,1,2 --bandwidth 2 --outdir "$OUT"
    ;;
  circ)
    "$PY" scaling_benchmark.py --mode n --examples V --tag circ \
        --n-circ 4096,8192,16384,32768,65536,131072,262144,524288 \
        --seeds 0,1,2 --outdir "$OUT"
    ;;
  densecg)
    "$PY" scaling_benchmark.py --mode n --examples Id --tag densecg \
        --n-densecg 500,750,1000,1500,2000,3000 \
        --seeds 0,1,2 --k-lo 2 --k-hi 8 --outdir "$OUT"
    ;;
  m)
    "$PY" scaling_benchmark.py --mode m --tag msweep \
        --m-list 2,4,8,16,32,64,128 --m-sweep-n 1200 \
        --seeds 0,1,2 --outdir "$OUT"
    ;;
  plot)
    "$PY" scaling_benchmark.py --plot-only --outdir "$OUT"
    "$PY" make_paper_figure.py --outdir "$OUT"       # publication figure + slope table
    "$PY" analyze_scaling.py --outdir "$OUT"         # PASS/FAIL against Table 1
    ;;
  *)
    echo "unknown phase: $PHASE (expected main|huge|gen|circ|densecg|m|plot)"; exit 1
    ;;
esac

echo "done=$(date)"
echo "--- outputs in $(pwd)/$OUT ---"
ls -la "$OUT" || echo "NO OUTPUT DIRECTORY -- the sweep wrote nothing"
echo "run:  $PY analyze_scaling.py --outdir $OUT"
