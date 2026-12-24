#!/bin/bash

set -euo pipefail

cd "$HOME/DDoS"

# SLURM batch shells are non-interactive; ensure Lmod `module` is available
source /opt/ohpc/admin/lmod/lmod/init/profile 2>/dev/null || true
export MODULEPATH="/home/apps/modulefiles:/home/apps1/modulefiles:/home/apps_bk/modulefiles${MODULEPATH:+:$MODULEPATH}"

module load compiler/gcc/12.3

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$HOME/DDoS"

PACKAGE="DDoS_HPC_Binary_V1_20261223_104417"
ZIP="$ROOT/data/${PACKAGE}.zip"
PYTHON="/home/apps/anaconda3/bin/python"

echo "=== Execution environment ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"

grep Cpus_allowed_list /proc/self/status

free -h
df -h /tmp

test -f "$ZIP" || { echo "ERROR: dataset archive not found: $ZIP" >&2; exit 1; }
test -x "$ROOT/src/feature_extractor_v2" || { echo "ERROR: executable not found or not executable: $ROOT/src/feature_extractor_v2" >&2; exit 1; }
test -x "$PYTHON" || { echo "ERROR: python not found or not executable: $PYTHON" >&2; exit 1; }

AVAILABLE=$(df -B1 --output=avail /tmp | tail -1)

if [ "$AVAILABLE" -lt 8589934592 ]; then
    echo "Insufficient temporary storage."
    exit 1
fi

STAGE=$(mktemp -d "/tmp/ddos_${SLURM_JOB_ID}_XXXXXX")

trap 'rm -rf -- "$STAGE"' EXIT

echo "Temporary staging directory: $STAGE"

TIMINGS="$ROOT/logs/sequential_timings_${SLURM_JOB_ID}.csv"

echo "dataset,stage,repeat,wall_seconds,user_seconds,system_seconds,max_rss_kib" \
    > "$TIMINGS"

time_csv() {
    local timings="$1"
    local prefix="$2"
    shift 2
    "$PYTHON" - "$timings" "$prefix" "$@" <<'PY'
import csv
import resource
import subprocess
import sys
import time

timings_path = sys.argv[1]
prefix = sys.argv[2]
cmd = sys.argv[3:]

if not cmd:
    print("ERROR: no command to time", file=sys.stderr)
    sys.exit(2)

start_wall = time.perf_counter()
start_ru = resource.getrusage(resource.RUSAGE_CHILDREN)

result = subprocess.run(cmd)

end_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
end_wall = time.perf_counter()

wall = end_wall - start_wall
user_cpu = end_ru.ru_utime - start_ru.ru_utime
system_cpu = end_ru.ru_stime - start_ru.ru_stime
max_rss_kib = end_ru.ru_maxrss

row = [prefix, f"{wall:.6f}", f"{user_cpu:.6f}", f"{system_cpu:.6f}", str(max_rss_kib)]

with open(timings_path, "a", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(row)

sys.exit(result.returncode)
PY
}

for DATASET in train_2019 test_2018; do

    echo
    echo "========================================"
    echo "Dataset: $DATASET"
    echo "========================================"

    mkdir "$STAGE/$DATASET"

    DATA="$STAGE/$DATASET"

    if [ "$DATASET" = "train_2019" ]; then

        EXPECTED_WINDOWS=10355
        EXPECTED_FLOWS=69944838

        FLOW_SHA="aa2f2a68b9ff646ca88993dcf128bd68b76ae8430f0c1001c85fc870216c85e5"
        WINDOW_SHA="e8a505b8f2fe4d2e123573de70d295fe4df7c424d3c24ea4219d2a40a8a492fe"
        LABEL_SHA="b5939f597cb73133e152bf0af9cdd09d89a52b8e3b3a93d3c475924ae3e275b2"

    else

        EXPECTED_WINDOWS=72170
        EXPECTED_FLOWS=19487055

        FLOW_SHA="19491b8dbe8ba342e9e0905e80cc2c3a3c411e266cabc0bbccecde30aa0deae8"
        WINDOW_SHA="dd9f84548f2e80285a71d7854a79b8bd5f9163385c2313f5be5cea896e4b0112"
        LABEL_SHA="799cf2fcc920cc28ebf09f73f872a1098f9db3fddcaeb74299b403a562b191fe"

    fi

    echo "=== Extracting dataset ==="

    time_csv "$TIMINGS" "$DATASET,extraction,1" \
        unzip -q -j -n "$ZIP" \
        "$PACKAGE/$DATASET/flows.bin" \
        "$PACKAGE/$DATASET/windows.bin" \
        "$PACKAGE/$DATASET/window_labels.parquet" \
        -d "$DATA"

    echo "=== Binary integrity verification ==="

    (
        cd "$DATA"

        printf '%s  flows.bin\n' "$FLOW_SHA"
        printf '%s  windows.bin\n' "$WINDOW_SHA"
        printf '%s  window_labels.parquet\n' "$LABEL_SHA"

    ) > "$DATA/checksums.sha256"

    (
        cd "$DATA"
        sha256sum -c checksums.sha256
    )

    du -sh "$DATA"

    echo "=== Sequential feature extraction ==="

    for REP in 1 2 3; do

        echo
        echo "Repetition: $REP"

        OUT="$DATA/features_${REP}.csv"

        time_csv "$TIMINGS" "$DATASET,feature_extraction,$REP" \
            "$ROOT/src/feature_extractor_v2" \
            "$DATA/flows.bin" \
            "$DATA/windows.bin" \
            "$OUT"

        test "$(wc -l < "$OUT")" \
            -eq "$((EXPECTED_WINDOWS + 1))"

        if [ "$REP" -gt 1 ]; then

            cmp "$DATA/features_1.csv" "$OUT"

            echo "Repetition output: IDENTICAL"

            rm -- "$OUT"

        fi

    done

    echo
    echo "=== Production output validation ==="

    export DATA EXPECTED_WINDOWS EXPECTED_FLOWS DATASET

    /home/apps/anaconda3/bin/python - <<'PY'
import csv
import math
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

data = Path(os.environ["DATA"])
expected_windows = int(os.environ["EXPECTED_WINDOWS"])
expected_flows = int(os.environ["EXPECTED_FLOWS"])

dataset = os.environ["DATASET"]
dataset_code = 0 if dataset == "train_2019" else 1

capture_codes = {
    "01-12": 0,
    "03-11": 1,
    "NF-CICIDS2018-v3": 2
}

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

labels = pq.read_table(
    data / "window_labels.parquet"
).to_pylist()

label_index = {}

for row in labels:
    key = (
        dataset_code,
        capture_codes[row["capture_id"]],
        row["window_id"]
    )

    check(key not in label_index, "Duplicate label key")
    label_index[key] = row

seen = set()
label_counts = Counter()

total_flows = 0
total_packets = 0
total_bytes = 0

with (data / "features_1.csv").open() as file:

    reader = csv.DictReader(file)

    check(
        len(reader.fieldnames) == 36,
        "Invalid feature schema"
    )

    for row in reader:

        key = (
            int(row["dataset_code"]),
            int(row["capture_code"]),
            int(row["window_id"])
        )

        check(key not in seen, "Duplicate feature key")
        check(key in label_index, "Missing ground truth")

        label = label_index[key]

        count = int(row["flow_count"])

        check(
            count == label["flow_count"],
            "Flow count mismatch"
        )

        for name, value in row.items():

            if name in {
                "dataset_code",
                "capture_code",
                "window_id"
            }:
                continue

            value = float(value)

            check(
                math.isfinite(value) and value >= 0,
                f"Invalid feature: {name}"
            )

        check(
            0 <= float(row["density"]) <= 1,
            "Invalid density"
        )

        for name in [
            "source_concentration",
            "destination_concentration"
        ]:
            check(
                0 <= float(row[name]) <= 1,
                "Invalid concentration"
            )

        seen.add(key)

        total_flows += count
        total_packets += int(row["total_packets"])
        total_bytes += int(row["total_bytes"])

        label_counts[label["window_label"]] += 1

check(seen == set(label_index), "Incomplete label alignment")
check(len(seen) == expected_windows, "Window count mismatch")
check(total_flows == expected_flows, "Flow count mismatch")

expected_labels = (
    {0: 1761, 1: 8594}
    if dataset == "train_2019"
    else {0: 52083, 1: 1716, -1: 18371}
)

check(
    dict(label_counts) == expected_labels,
    "Unexpected label distribution"
)

print("Dataset:", dataset)
print("Windows:", len(seen))
print("Flows:", total_flows)
print("Packets:", total_packets)
print("Bytes:", total_bytes)
print("Benign windows:", label_counts[0])
print("DDoS windows:", label_counts[1])
print("Excluded windows:", label_counts[-1])

print("PRODUCTION_OUTPUT_VALIDATION_PASSED")
PY

    FINAL="$ROOT/logs/${DATASET}_sequential_${SLURM_JOB_ID}.csv"

    test ! -e "$FINAL"

    cp -- "$DATA/features_1.csv" "${FINAL}.partial"
    mv -- "${FINAL}.partial" "$FINAL"

    sha256sum "$FINAL"

    ls -lh "$FINAL"

    rm -rf -- "$DATA"

    echo "Dataset completed: $DATASET"

done

echo
echo "=== Sequential timing results ==="

cat "$TIMINGS"

echo
echo "FULL_PRODUCTION_SEQUENTIAL_PASSED"
