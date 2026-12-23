#!/bin/bash
#SBATCH --job-name=ddos_bench_2n
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=40
#SBATCH --cpus-per-task=1
#SBATCH --time=00:35:00
#SBATCH --output=/home/amitkumar/DDoS/logs/bench_2n_%j.out
#SBATCH --error=/home/amitkumar/DDoS/logs/bench_2n_%j.err

set -euo pipefail

cd "$HOME/DDoS"
source /opt/ohpc/admin/lmod/lmod/init/profile 2>/dev/null || true
export MODULEPATH="/home/apps/modulefiles:/home/apps1/modulefiles:/home/apps_bk/modulefiles${MODULEPATH:+:$MODULEPATH}"
module load compiler/gcc/12.3 compiler/openmpi/4.1.5

export UCX_TLS=rc,sm,self
export UCX_LOG_LEVEL=warn
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$HOME/DDoS"
PACKAGE="DDoS_HPC_Binary_V1_20261223_104417"
ZIP="$ROOT/data/${PACKAGE}.zip"
PYTHON="/home/apps/anaconda3/bin/python"
HELPER="$ROOT/src/bench_helper.py"
CMP="$ROOT/src/compare_features.py"
BIN_HYB="$ROOT/src/feature_extractor_hybrid"
TIMINGS="$ROOT/logs/hpc_bench_2n_${SLURM_JOB_ID}.csv"

echo "=== Multi-Node (2 nodes x 40 CPUs = 80 CPUs) Production Benchmark ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
scontrol show hostnames "$SLURM_NODELIST"

STAGE="/tmp/ddos_2n_${SLURM_JOB_ID}"
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c "mkdir -p '$STAGE'; echo \"\$(hostname): \$(df -h /tmp | tail -1)\""
trap 'srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 rm -rf -- "$STAGE" || true' EXIT

for DATASET in train_2019 test_2018; do
    echo ""
    echo "========================================"
    echo "DATASET: $DATASET (2 nodes)"
    echo "========================================"
    DATA="$STAGE/$DATASET"

    if [ "$DATASET" = "train_2019" ]; then
        FLOW_SHA="aa2f2a68b9ff646ca88993dcf128bd68b76ae8430f0c1001c85fc870216c85e5"
        WINDOW_SHA="e8a505b8f2fe4d2e123573de70d295fe4df7c424d3c24ea4219d2a40a8a492fe"
        LABEL_SHA="b5939f597cb73133e152bf0af9cdd09d89a52b8e3b3a93d3c475924ae3e275b2"
        REF="$ROOT/logs/train_2019_sequential_195658.csv"
    else
        FLOW_SHA="19491b8dbe8ba342e9e0905e80cc2c3a3c411e266cabc0bbccecde30aa0deae8"
        WINDOW_SHA="dd9f84548f2e80285a71d7854a79b8bd5f9163385c2313f5be5cea896e4b0112"
        LABEL_SHA="799cf2fcc920cc28ebf09f73f872a1098f9db3fddcaeb74299b403a562b191fe"
        REF="$ROOT/logs/test_2018_sequential_195658.csv"
    fi

    # Stage onto BOTH nodes independently into local memory-backed /tmp
    "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "staging_2n" 2 2 1 "na" 1 "per_node_extraction" "unavailable_mpi" -- \
        srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c "
            set -euo pipefail
            mkdir -p '$DATA'
            unzip -q -j -n '$ZIP' '$PACKAGE/$DATASET/flows.bin' '$PACKAGE/$DATASET/windows.bin' '$PACKAGE/$DATASET/window_labels.parquet' -d '$DATA'
            cd '$DATA'
            printf '%s  flows.bin\n%s  windows.bin\n%s  window_labels.parquet\n' '$FLOW_SHA' '$WINDOW_SHA' '$LABEL_SHA' | sha256sum -c
            echo \"\$(hostname): staged OK\"
        "

    # 1. Multi-node MPI scaling (pure MPI, equal ranks per node)
    echo "--- Multi-node MPI scaling (3 reps each) ---"
    for CFG in "2:1" "4:2" "8:4" "16:8" "32:16" "48:24" "80:40"; do
        R="${CFG%%:*}"
        PPR="${CFG##*:}"
        for REP in 1 2 3; do
            OUT="$DATA/out.csv"
            rm -f "$OUT"
            OMP_NUM_THREADS=1 "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "mpi_2n" 2 "$R" 1 "dynamic" "$REP" "feature_extraction" "unavailable_mpi" -- \
                mpirun --mca pml ucx --mca btl ^openib --bind-to core --map-by "ppr:${PPR}:node:pe=1" \
                -np "$R" -x OMP_NUM_THREADS -x UCX_TLS -x UCX_LOG_LEVEL \
                "$BIN_HYB" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode mpi --threads 1 --skip-unit-tests
            if [ "$REP" -eq 1 ]; then
                "$PYTHON" "$CMP" "$REF" "$OUT"
            fi
            rm -f "$OUT"
        done
    done

    # 2. Multi-node Hybrid MPI+OpenMP (equal ranks per node)
    echo "--- Multi-node Hybrid MPI+OpenMP (3 reps each) ---"
    for CFG in "2:1:4" "4:2:4" "2:1:8" "4:2:8" "2:1:24" "4:2:12" "2:1:40" "4:2:20" "8:4:10"; do
        R=$(echo "$CFG" | cut -d: -f1)
        PPR=$(echo "$CFG" | cut -d: -f2)
        T=$(echo "$CFG" | cut -d: -f3)
        for REP in 1 2 3; do
            OUT="$DATA/out.csv"
            rm -f "$OUT"
            OMP_NUM_THREADS="$T" "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "hybrid_2n" 2 "$R" "$T" "dynamic" "$REP" "feature_extraction" "unavailable_mpi" -- \
                mpirun --mca pml ucx --mca btl ^openib --bind-to core --map-by "ppr:${PPR}:node:pe=${T}" \
                -np "$R" -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x UCX_TLS -x UCX_LOG_LEVEL \
                "$BIN_HYB" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode hybrid --threads "$T" --schedule dynamic --chunk 4 --skip-unit-tests
            if [ "$REP" -eq 1 ]; then
                "$PYTHON" "$CMP" "$REF" "$OUT"
                # Save final validated hybrid feature CSV once for the 4x12 (48-CPU) config
                if [ "$R" = "4" ] && [ "$T" = "12" ]; then
                    FINAL="$ROOT/logs/${DATASET}_hybrid_${SLURM_JOB_ID}.csv"
                    cp -- "$OUT" "${FINAL}.partial"
                    mv -- "${FINAL}.partial" "$FINAL"
                    sha256sum "$FINAL"
                fi
            fi
            rm -f "$OUT"
        done
    done

    srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 rm -rf -- "$DATA"
    echo "Finished dataset (2n): $DATASET"
done

echo ""
echo "MULTI_NODE_PRODUCTION_BENCHMARK_PASSED"
echo "Timings saved to: $TIMINGS"
