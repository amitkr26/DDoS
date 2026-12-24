#!/bin/bash
#SBATCH --job-name=ddos_p17_3_reg
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/home/amitkumar/DDoS/phase17_3_regression/logs/p17_3_%j.out
#SBATCH --error=/home/amitkumar/DDoS/phase17_3_regression/logs/p17_3_%j.err

set -euo pipefail

REG="/home/amitkumar/DDoS/phase17_3_regression"
cd "$REG"
source /opt/ohpc/admin/lmod/lmod/init/profile 2>/dev/null || true
export MODULEPATH="/home/apps/modulefiles:/home/apps1/modulefiles:/home/apps_bk/modulefiles${MODULEPATH:+:$MODULEPATH}"
module load compiler/gcc/12.3 compiler/openmpi/4.1.5

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

echo "=== Compute Node Context ==="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "CPUs: ${SLURM_NTASKS}"
lscpu | grep -E 'Model name|Socket|Core|Thread' || true
g++ --version | head -n 2
mpirun --version | head -n 2

/home/apps/anaconda3/bin/python -B "$REG/phase17_3_suite.py"
