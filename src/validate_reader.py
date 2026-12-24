import csv
import math
import struct
from pathlib import Path

import pyarrow
import pyarrow.parquet as pq


pilot = Path("data/pilot")
summary_path = Path("logs/pilot_summary_195644.csv")

# Independent binary format definitions.
header_format = struct.Struct("<8sIIIIQQI20s")
flow_format = struct.Struct("<qdQQQQIIHHB3x")
window_format = struct.Struct("<qQQII")

assert header_format.size == 64
assert flow_format.size == 64
assert window_format.size == 32


def read_header(file, magic, record_size):
    header = header_format.unpack(file.read(64))

    assert header[0] == magic
    assert header[1] == 1
    assert header[2] == 64
    assert header[3] == record_size
    assert header[4] == 0x01020304
    assert header[6] == 5000
    assert header[7] == 0
    assert header[8] == bytes(20)

    return header


print("=== Python environment ===")
print("PyArrow version:", pyarrow.__version__)

with summary_path.open(newline="") as file:
    cpp_rows = list(csv.DictReader(file))

assert len(cpp_rows) == 416

print("\n=== Independent binary decoding ===")

integer_checks = 0
floating_checks = 0
total_flows = 0
max_duration_error = 0.0

reference_windows = {}

with (
    (pilot / "flows.bin").open("rb") as flow_file,
    (pilot / "windows.bin").open("rb") as window_file
):
    flow_header = read_header(
        flow_file, b"DDOSFLW1", 64
    )

    window_header = read_header(
        window_file, b"DDOSWIN1", 32
    )

    assert flow_header[5] == 200433
    assert window_header[5] == 416

    for row in cpp_rows:

        window_id, offset, count, capture, reserved = (
            window_format.unpack(window_file.read(32))
        )

        assert reserved == 0
        assert offset == total_flows
        assert count > 0
        assert capture == 1

        flow_file.seek(64 + offset * 64)

        raw = flow_file.read(count * 64)

        assert len(raw) == count * 64

        records = list(flow_format.iter_unpack(raw))

        assert len(records) == count

        previous = None

        for i, record in enumerate(records):

            timestamp, duration = record[:2]

            assert timestamp // 5000 == window_id
            assert math.isfinite(duration)
            assert duration >= 0

            # All eleven numerical fields follow the
            # revised lexicographical sorting order.
            if previous is not None:
                assert record >= previous

            previous = record

            start = i * 64 + 61
            assert raw[start:start + 3] == bytes(3)

        expected = {
            "dataset_code": 0,
            "capture_code": capture,
            "window_id": window_id,
            "record_offset": offset,
            "flow_count": count,
            "first_timestamp_ms": records[0][0],
            "last_timestamp_ms": records[-1][0],
            "packets_1": sum(r[2] for r in records),
            "packets_2": sum(r[3] for r in records),
            "bytes_1": sum(r[4] for r in records),
            "bytes_2": sum(r[5] for r in records),
            "self_loops": sum(r[6] == r[7] for r in records),
            "zero_duration": sum(r[1] == 0 for r in records),
            "zero_bytes": sum(
                r[4] == 0 and r[5] == 0
                for r in records
            ),
            "zero_packets": sum(
                r[2] == 0 and r[3] == 0
                for r in records
            )
        }

        for field, value in expected.items():

            actual = int(row[field])

            if actual != value:
                raise RuntimeError(
                    f"Window {window_id}, field {field}: "
                    f"C++={actual}, Python={value}"
                )

            integer_checks += 1

        # math.fsum provides a more accurate reference sum.
        expected_duration = math.fsum(
            r[1] for r in records
        )

        actual_duration = float(row["duration_sum_ms"])

        error = abs(
            actual_duration - expected_duration
        )

        max_duration_error = max(
            max_duration_error, error
        )

        if not math.isclose(
            actual_duration,
            expected_duration,
            rel_tol=1e-10,
            abs_tol=1e-8
        ):
            raise RuntimeError(
                f"Duration mismatch in window {window_id}"
            )

        floating_checks += 1

        key = (capture, window_id)

        assert key not in reference_windows

        reference_windows[key] = count

        total_flows += count

    assert window_file.read(1) == b""
    assert flow_file.read(1) == b""

assert total_flows == 200433
assert integer_checks == 416 * 15
assert floating_checks == 416

print("Windows independently decoded:", len(reference_windows))
print("Flows independently decoded:", total_flows)
print("Integer comparisons:", integer_checks)
print("Floating-point comparisons:", floating_checks)
print("Maximum duration error (ms):", max_duration_error)
print("Total summary comparisons:", integer_checks + floating_checks)

print("INDEPENDENT_NUMERICAL_COMPARISON_PASSED")


print("\n=== Ground-truth Parquet compatibility ===")

labels = pq.read_table(
    pilot / "window_labels.parquet"
)

print("Rows:", labels.num_rows)
print("Columns:", labels.num_columns)
print("Schema:")
print(labels.schema)

assert labels.num_rows == 416

required = {
    "window_id",
    "flow_count",
    "window_label"
}

assert required.issubset(labels.column_names)

capture_codes = {
    "01-12": 0,
    "03-11": 1,
    "NF-CICIDS2018-v3": 2
}

label_counts = {}
seen = set()
label_flow_total = 0

for row in labels.to_pylist():

    if "capture_code" in row:
        capture = int(row["capture_code"])
    elif "capture_id" in row:
        capture = capture_codes[row["capture_id"]]
    else:
        raise RuntimeError("Missing capture identity")

    key = (capture, int(row["window_id"]))

    assert key not in seen
    assert key in reference_windows

    count = int(row["flow_count"])

    assert count == reference_windows[key]

    label = int(row["window_label"])

    assert label in (0, 1)

    label_counts[label] = label_counts.get(label, 0) + 1

    seen.add(key)
    label_flow_total += count

assert seen == set(reference_windows)
assert label_flow_total == 200433

print("Matched window identities:", len(seen))
print("Ground-truth flow total:", label_flow_total)
print("Benign windows:", label_counts.get(0, 0))
print("DDoS windows:", label_counts.get(1, 0))

print("PARQUET_COMPATIBILITY_TEST_PASSED")
print("GROUND_TRUTH_ALIGNMENT_PASSED")

print("\nINDEPENDENT_READER_VALIDATION_PASSED")
