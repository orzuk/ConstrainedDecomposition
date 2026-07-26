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
# The phases are INDEPENDENT and write into the same resumable CSV cache, so
# submit them as separate jobs and they run in parallel:
#
#   sbatch --job-name=main  run_scaling.sh main    # Ex. I, II, III, IV
#   sbatch --job-name=huge  run_scaling.sh huge    # Ex. IVb: banded to n = 2.6e5
#   sbatch --job-name=gen   run_scaling.sh gen     # Ex. IVg: generic solver (before/after)
#   sbatch --job-name=msw   run_scaling.sh m       # the m-sweep
#   sbatch --job-name=plot  run_scaling.sh plot    # after the others finish
#
# Monitor:   squeue -u $USER ; tail -f scaling_<name>_<jobid>.out
# Resumable: re-submitting continues from the CSV cache in scaling_outputs/.
#
# Phase notes:
#   main - Ex. I and II are dense O(n^3); n=3000 is the slow point.
#   huge - Ex. IVb uses BAND storage end to end and skips the dense B output, so
#          it is O(n b^2) time and O(n b) memory. This is the curve that shows
#          the O(n b^2) claim over ~1.5 decades instead of ~1.
#   gen  - the OLD generic path on the same banded problem, kept only as the
#          "before" curve. It is ~n^2.6 per iteration, so keep its n grid small
#          or it will dominate the whole benchmark.

set -e
PHASE="${1:-main}"

# --- HUJI cluster paths (same as run_demo.sh; edit if your setup differs) ---
VENV="/sci/labs/orzuk/orzuk/my-python-venv/bin/activate"
WORKDIR="/sci/labs/orzuk/orzuk/github/ConstrainedDecomposition"

source "$VENV"
cd "$WORKDIR" || { echo "workdir not found: $WORKDIR"; exit 1; }

# --- single-threaded BLAS => clean asymptotic slopes (fixed thread count) ---
export SCALING_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

OUT=scaling_outputs
echo "host=$(hostname)  phase=$PHASE  start=$(date)"

case "$PHASE" in
  main)
    python scaling_benchmark.py --mode n --examples I,II,III,IV \
        --n-dense 250,500,1000,1500,2000,3000 \
        --n-cheap 500,1000,2000,4000,8000 \
        --seeds 0,1,2 --bandwidth 2 --outdir "$OUT"
    ;;
  huge)
    python scaling_benchmark.py --mode n --examples IVb \
        --n-huge 4000,8000,16000,32000,64000,128000,256000 \
        --seeds 0,1,2 --bandwidth 2 --outdir "$OUT"
    ;;
  gen)
    python scaling_benchmark.py --mode n --examples IVg \
        --n-cheap 500,1000,2000,4000 \
        --seeds 0,1,2 --bandwidth 2 --outdir "$OUT"
    ;;
  m)
    python scaling_benchmark.py --mode m \
        --m-list 2,4,8,16,32,64,128 --m-sweep-n 1200 \
        --seeds 0,1,2 --outdir "$OUT"
    ;;
  plot)
    python scaling_benchmark.py --plot-only --outdir "$OUT"
    ;;
  *)
    echo "unknown phase: $PHASE (expected main|huge|gen|m|plot)"; exit 1
    ;;
esac

echo "done=$(date)"
