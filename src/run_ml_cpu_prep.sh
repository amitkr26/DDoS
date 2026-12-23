#!/bin/bash
#SBATCH --job-name=ddos_ml_cpu
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=/home/amitkumar/DDoS/logs/ml_cpu_full_%j.out
#SBATCH --error=/home/amitkumar/DDoS/logs/ml_cpu_full_%j.err

set -euo pipefail

cd "$HOME/DDoS"
PYTHON="/home/apps/anaconda3/bin/python"
ROOT="$HOME/DDoS"
PACKAGE="DDoS_HPC_Binary_V1_20261223_104417"
ZIP="$ROOT/data/${PACKAGE}.zip"

TRAIN_CSV="$1"
TEST_CSV="$2"
SRC_LABEL="${3:-hybrid_4x12_2n_verified}"

STAGE=$(mktemp -d "/tmp/ddos_lbl_${SLURM_JOB_ID}_XXXXXX")
trap 'rm -rf -- "$STAGE" || true' EXIT

echo "=== Extracting window_labels.parquet files into temp stage ==="
unzip -q -j "$ZIP" "$PACKAGE/train_2019/window_labels.parquet" -d "$STAGE/train"
unzip -q -j "$ZIP" "$PACKAGE/test_2018/window_labels.parquet" -d "$STAGE/test"

echo "=== Running Phase 11 & 12 (sklearn LR + RF + NPZ export) ==="
"$PYTHON" "$ROOT/src/prepare_ml_and_cpu.py" \
    --train-csv "$TRAIN_CSV" \
    --test-csv "$TEST_CSV" \
    --train-labels "$STAGE/train/window_labels.parquet" \
    --test-labels "$STAGE/test/window_labels.parquet" \
    --out-dir "$ROOT/results/ml" \
    --source-label "$SRC_LABEL"

echo "ML_CPU_PREP_JOB_PASSED"
