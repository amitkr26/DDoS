#!/bin/bash
#SBATCH --job-name=ddos_ml_gpu
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=/home/amitkumar/DDoS/logs/ml_gpu_%j.out
#SBATCH --error=/home/amitkumar/DDoS/logs/ml_gpu_%j.err

set -euo pipefail

cd "$HOME/DDoS"
echo "=== PyTorch MLP Training & CPU vs A100 GPU Benchmark ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,utilization.gpu --format=csv

PY_PT="/home/apps1/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python"
test -x "$PY_PT" || { echo "ERROR: PyTorch env missing: $PY_PT"; exit 1; }

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

"$PY_PT" "$HOME/DDoS/src/run_mlp_gpu.py" --data-dir "$HOME/DDoS/results/ml"

echo "=== GPU state after benchmark ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
echo "ML_GPU_JOB_PASSED"
