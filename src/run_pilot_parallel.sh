#!/bin/bash
#SBATCH --job-name=ddos_pilot_par
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00
#SBATCH --output=/home/amitkumar/DDoS/logs/pilot_parallel_%j.out
#SBATCH --error=/home/amitkumar/DDoS/logs/pilot_parallel_%j.err

set -euo pipefail

cd "$HOME/DDoS"
source /opt/ohpc/admin/lmod/lmod/init/profile 2>/dev/null || true
export MODULEPATH="/home/apps/modulefiles:/home/apps1/modulefiles:/home/apps_bk/modulefiles${MODULEPATH:+:$MODULEPATH}"
module load compiler/gcc/12.3 compiler/openmpi/4.1.5

export UCX_TLS=rc,sm,self
export UCX_LOG_LEVEL=warn
export OMP_PROC_BIND=close
export OMP_PLACES=cores

ROOT="$HOME/DDoS"
PILOT="$ROOT/data/pilot"
REF="$ROOT/logs/pilot_features_195650.csv"
PYTHON="/home/apps/anaconda3/bin/python"
TMPDIR_JOB="/tmp/ddos_pilot_${SLURM_JOB_ID}"

# Create and clean per-node temp dir
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 mkdir -p "$TMPDIR_JOB"
trap 'srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 rm -rf -- "$TMPDIR_JOB" || true' EXIT

echo "=== Pilot Parallel Validation ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
scontrol show hostnames "$SLURM_NODELIST"

echo "--- 1. Sequential reference check (feature_extractor_omp --mode seq) ---"
srun -N1 -n1 -c1 env OMP_NUM_THREADS=1 "$ROOT/src/feature_extractor_omp" \
    "$PILOT/flows.bin" "$PILOT/windows.bin" "$TMPDIR_JOB/pilot_seq.csv" --mode seq
"$PYTHON" "$ROOT/src/compare_features.py" "$REF" "$TMPDIR_JOB/pilot_seq.csv"

echo "--- 2. OpenMP 4 threads (dynamic, guided, static) ---"
for SCHED in dynamic guided static; do
    OUT="$TMPDIR_JOB/pilot_omp_${SCHED}.csv"
    srun -N1 -n1 -c4 env OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores \
        "$ROOT/src/feature_extractor_omp" \
        "$PILOT/flows.bin" "$PILOT/windows.bin" "$OUT" \
        --mode omp --threads 4 --schedule "$SCHED" --chunk 4
    "$PYTHON" "$ROOT/src/compare_features.py" "$REF" "$OUT"
done

echo "--- 3. MPI 4 ranks x 1 thread (2 nodes x 2 ranks/node) ---"
OMP_NUM_THREADS=1 mpirun --mca pml ucx --bind-to core --map-by ppr:2:node:pe=1 \
    -np 4 -x OMP_NUM_THREADS -x UCX_TLS -x UCX_LOG_LEVEL \
    "$ROOT/src/feature_extractor_hybrid" \
    "$PILOT/flows.bin" "$PILOT/windows.bin" "$TMPDIR_JOB/pilot_mpi4.csv" \
    --mode mpi --threads 1
"$PYTHON" "$ROOT/src/compare_features.py" "$REF" "$TMPDIR_JOB/pilot_mpi4.csv"

echo "--- 4. Hybrid MPI+OpenMP (2 ranks x 2 threads, 2 nodes x 1 rank/node) ---"
OMP_NUM_THREADS=2 mpirun --mca pml ucx --bind-to core --map-by ppr:1:node:pe=2 \
    -np 2 -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x UCX_TLS -x UCX_LOG_LEVEL \
    "$ROOT/src/feature_extractor_hybrid" \
    "$PILOT/flows.bin" "$PILOT/windows.bin" "$TMPDIR_JOB/pilot_hyb2x2.csv" \
    --mode hybrid --threads 2 --schedule dynamic --chunk 4
"$PYTHON" "$ROOT/src/compare_features.py" "$REF" "$TMPDIR_JOB/pilot_hyb2x2.csv"

echo "ALL_PILOT_PARALLEL_VALIDATION_PASSED"
