#!/bin/bash
#SBATCH --job-name=ddos_p17_4_ver
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/amitkumar/DDoS/phase17_4_verification/logs/p17_4_%j.out
#SBATCH --error=/home/amitkumar/DDoS/phase17_4_verification/logs/p17_4_%j.err

set -euo pipefail

VER_DIR="/home/amitkumar/DDoS/phase17_4_verification"
cd "$VER_DIR"

mkdir -p "$VER_DIR/logs" "$VER_DIR/artifacts" "$VER_DIR/workspace/src"
ln -sfn /home/amitkumar/DDoS/results "$VER_DIR/workspace/results"

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1

echo "=== Phase 17.4 Compute Node Context ==="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"
lscpu | grep -E 'Model name|Socket|Core|Thread' || true
/home/apps/anaconda3/bin/python --version

/home/apps/anaconda3/bin/python -B "$VER_DIR/phase17_4_verify.py"
