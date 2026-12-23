#!/bin/bash
#SBATCH --job-name=ddos_bench_1n
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --output=/home/amitkumar/DDoS/logs/bench_1n_%j.out
#SBATCH --error=/home/amitkumar/DDoS/logs/bench_1n_%j.err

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
BIN_OMP="$ROOT/src/feature_extractor_omp"
BIN_HYB="$ROOT/src/feature_extractor_hybrid"
TIMINGS="$ROOT/logs/hpc_bench_1n_${SLURM_JOB_ID}.csv"

echo "=== Single-Node 48-Core Production Benchmark ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs on node: $SLURM_CPUS_ON_NODE | NTASKS: $SLURM_NTASKS"
grep Cpus_allowed_list /proc/self/status
lscpu | grep -E "Model name|Socket|Thread|Core|NUMA" | head -n 10
free -h
df -h /tmp

STAGE=$(mktemp -d "/tmp/ddos_1n_${SLURM_JOB_ID}_XXXXXX")
trap 'rm -rf -- "$STAGE" || true' EXIT

for DATASET in train_2019 test_2018; do
    echo ""
    echo "========================================"
    echo "DATASET: $DATASET"
    echo "========================================"
    DATA="$STAGE/$DATASET"
    mkdir -p "$DATA"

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

    "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "staging" 1 1 1 "na" 1 "extraction" "process_hwm" -- \
        unzip -q -j -n "$ZIP" \
        "$PACKAGE/$DATASET/flows.bin" \
        "$PACKAGE/$DATASET/windows.bin" \
        "$PACKAGE/$DATASET/window_labels.parquet" \
        -d "$DATA"

    (cd "$DATA" && printf '%s  flows.bin\n%s  windows.bin\n%s  window_labels.parquet\n' "$FLOW_SHA" "$WINDOW_SHA" "$LABEL_SHA" | sha256sum -c)

    # 1. Matching sequential baseline (same executable, same node, same staging)
    echo "--- Sequential (1 thread, 3 reps) ---"
    for REP in 1 2 3; do
        OUT="$DATA/out.csv"
        rm -f "$OUT"
        OMP_NUM_THREADS=1 "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "seq" 1 1 1 "none" "$REP" "feature_extraction" "process_hwm" -- \
            "$BIN_OMP" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode seq --threads 1 --skip-unit-tests
        if [ "$REP" -eq 1 ]; then
            "$PYTHON" "$CMP" "$REF" "$OUT"
        fi
        rm -f "$OUT"
    done

    # 2. OpenMP scaling: 1, 2, 4, 8, 16, 24, 48 threads (dynamic, chunk 4)
    echo "--- OpenMP scaling (dynamic, chunk=4, 3 reps each) ---"
    for T in 1 2 4 8 16 24 48; do
        for REP in 1 2 3; do
            OUT="$DATA/out.csv"
            rm -f "$OUT"
            OMP_NUM_THREADS="$T" "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "omp" 1 1 "$T" "dynamic" "$REP" "feature_extraction" "process_hwm" -- \
                "$BIN_OMP" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode omp --threads "$T" --schedule dynamic --chunk 4 --skip-unit-tests
            if [ "$REP" -eq 1 ]; then
                "$PYTHON" "$CMP" "$REF" "$OUT"
            fi
            rm -f "$OUT"
        done
    done

    # OpenMP schedule comparison at 16 threads (1 rep each: static vs guided vs dynamic already done)
    echo "--- OpenMP schedule comparison at 16 threads ---"
    for SCHED in static guided; do
        OUT="$DATA/out.csv"
        rm -f "$OUT"
        OMP_NUM_THREADS=16 "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "omp" 1 1 16 "$SCHED" 1 "feature_extraction" "process_hwm" -- \
            "$BIN_OMP" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode omp --threads 16 --schedule "$SCHED" --chunk 4 --skip-unit-tests
        "$PYTHON" "$CMP" "$REF" "$OUT"
        rm -f "$OUT"
    done

    # 3. Single-node MPI scaling: 1, 2, 4, 8, 16, 24, 48 ranks x 1 thread
    echo "--- Single-node MPI scaling (3 reps each) ---"
    for R in 1 2 4 8 16 24 48; do
        for REP in 1 2 3; do
            OUT="$DATA/out.csv"
            rm -f "$OUT"
            OMP_NUM_THREADS=1 "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "mpi" 1 "$R" 1 "dynamic" "$REP" "feature_extraction" "unavailable_mpi" -- \
                mpirun --mca pml ucx --mca btl ^openib --bind-to core --map-by slot:pe=1 \
                -np "$R" -x OMP_NUM_THREADS -x UCX_TLS -x UCX_LOG_LEVEL \
                "$BIN_HYB" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode mpi --threads 1 --skip-unit-tests
            if [ "$REP" -eq 1 ]; then
                "$PYTHON" "$CMP" "$REF" "$OUT"
            fi
            rm -f "$OUT"
        done
    done

    # 4. Single-node Hybrid MPI+OpenMP
    echo "--- Single-node Hybrid MPI+OpenMP (3 reps each) ---"
    for CFG in "2:4" "4:4" "2:8" "4:8" "2:24" "4:12" "6:8"; do
        R="${CFG%%:*}"
        T="${CFG##*:}"
        for REP in 1 2 3; do
            OUT="$DATA/out.csv"
            rm -f "$OUT"
            OMP_NUM_THREADS="$T" "$PYTHON" "$HELPER" "$TIMINGS" "$SLURM_JOB_ID" "$DATASET" "hybrid" 1 "$R" "$T" "dynamic" "$REP" "feature_extraction" "unavailable_mpi" -- \
                mpirun --mca pml ucx --mca btl ^openib --bind-to core --map-by slot:pe="$T" \
                -np "$R" -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x UCX_TLS -x UCX_LOG_LEVEL \
                "$BIN_HYB" "$DATA/flows.bin" "$DATA/windows.bin" "$OUT" --mode hybrid --threads "$T" --schedule dynamic --chunk 4 --skip-unit-tests
            if [ "$REP" -eq 1 ]; then
                "$PYTHON" "$CMP" "$REF" "$OUT"
            fi
            rm -f "$OUT"
        done
    done

    rm -rf -- "$DATA"
    echo "Finished dataset: $DATASET"
done

echo ""
echo "SINGLE_NODE_PRODUCTION_BENCHMARK_PASSED"
echo "Timings saved to: $TIMINGS"
