#!/bin/bash
#SBATCH --job-name=cd_scaling
#SBATCH --output=scaling_%j.out
#SBATCH --error=scaling_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=1
#
# Runtime-scaling benchmark for the four algebraic examples (Referee #2).
# Produces log-log runtime-vs-n and vs-m plots that validate Table 1.
#
# Submit:      sbatch run_scaling.sh
# Monitor:     squeue -u $USER ; tail -f scaling_<jobid>.out
# Resumable:   re-submitting continues from the CSV cache in scaling_outputs/.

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

echo "host=$(hostname)  start=$(date)"
python scaling_benchmark.py \
    --mode both \
    --examples I,II,III,IV \
    --n-dense 250,500,1000,1500,2000,3000 \
    --n-cheap 500,1000,2000,4000,8000 \
    --m-list  2,4,8,16,32,64 \
    --m-sweep-n 1200 \
    --seeds 0,1,2 \
    --bandwidth 2 \
    --outdir scaling_outputs
echo "done=$(date)"
