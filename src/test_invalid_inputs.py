import struct
import subprocess
import tempfile
from pathlib import Path


reader = Path("src/binary_reader_v5").resolve()

header_format = struct.Struct("<8sIIIIQQI20s")
flow_format = struct.Struct("<qdQQQQIIHHB3x")
window_format = struct.Struct("<qQQII")


def make_header(magic, record_size, count):
    return header_format.pack(
        magic,
        1,
        64,
        record_size,
        0x01020304,
        count,
        5000,
        0,
        bytes(20)
    )


# Four valid flows distributed across two windows.
records = [
    (10000, 1.0, 2, 0, 100, 0, 1, 2, 1000, 80, 6),
    (10000, 2.0, 3, 0, 150, 0, 1, 2, 1000, 80, 6),
    (15000, 3.0, 4, 0, 200, 0, 3, 4, 2000, 80, 6),
    (15001, 4.0, 5, 0, 250, 0, 3, 4, 2000, 80, 6)
]

valid_flows = (
    make_header(b"DDOSFLW1", 64, 4)
    + b"".join(flow_format.pack(*r) for r in records)
)

valid_windows = (
    make_header(b"DDOSWIN1", 32, 2)
    + window_format.pack(2, 0, 2, 0, 0)
    + window_format.pack(3, 2, 2, 0, 0)
)

assert len(valid_flows) == 320
assert len(valid_windows) == 128


# Modify a copy without changing the original bytes.
def change(data, offset, fmt, value):
    modified = bytearray(data)
    struct.pack_into(fmt, modified, offset, value)
    return bytes(modified)


def run_case(name, flows, windows, expected_error=None):
    with tempfile.TemporaryDirectory(
        prefix="ddos_reader_test_",
        dir="/tmp"
    ) as directory:

        root = Path(directory)

        flow_path = root / "flows.bin"
        window_path = root / "windows.bin"
        output_path = root / "summary.csv"

        flow_path.write_bytes(flows)
        window_path.write_bytes(windows)

        result = subprocess.run(
            [
                str(reader),
                str(flow_path),
                str(window_path),
                str(output_path)
            ],
            capture_output=True,
            text=True,
            timeout=10
        )

        if expected_error is None:
            passed = (
                result.returncode == 0
                and "COMPLETE_PILOT_PAYLOAD_TEST_PASSED"
                    in result.stdout
                and output_path.is_file()
                and len(output_path.read_text().splitlines()) == 3
            )
        else:
            passed = (
                result.returncode == 1
                and expected_error in result.stderr
                and "COMPLETE_PILOT_PAYLOAD_TEST_PASSED"
                    not in result.stdout
            )

        if not passed:
            print(f"FAIL | {name}")
            print("Return code:", result.returncode)
            print("Expected error:", expected_error)
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise RuntimeError("Reader test failed")

        print(f"PASS | {name}")


F = valid_flows
W = valid_windows

print("=== Valid synthetic control ===")

run_case("Valid control", F, W)

print("\n=== Invalid-input rejection tests ===")

tests = [
    (
        "Incorrect magic",
        b"BADMAGIC" + F[8:], W,
        "Invalid magic"
    ),
    (
        "Unsupported version",
        change(F, 8, "<I", 99), W,
        "Invalid header fields"
    ),
    (
        "Incorrect record size",
        change(F, 16, "<I", 32), W,
        "Invalid header fields"
    ),
    (
        "Incorrect endian marker",
        change(F, 20, "<I", 0x04030201), W,
        "Invalid header fields"
    ),
    (
        "Header reserved bytes",
        change(F, 44, "<B", 1), W,
        "Invalid reserved bytes"
    ),
    (
        "Truncated header",
        F[:40], W,
        "Incomplete header"
    ),
    (
        "Truncated payload",
        F[:-1], W,
        "File size mismatch"
    ),
    (
        "Incorrect record count",
        change(F, 24, "<Q", 5), W,
        "File size mismatch"
    ),
    (
        "Dataset code mismatch",
        F, change(W, 40, "<I", 1),
        "Dataset code mismatch"
    ),
    (
        "Empty window",
        F, change(W, 80, "<Q", 0),
        "Empty window"
    ),
    (
        "Incorrect record offset",
        F, change(W, 72, "<Q", 1),
        "Non-contiguous window offset"
    ),
    (
        "Out-of-bounds window",
        F, change(W, 80, "<Q", 5),
        "Window exceeds flow bounds"
    ),
    (
        "Invalid capture code",
        F, change(W, 88, "<I", 9),
        "Invalid capture code"
    ),
    (
        "Duplicate window ID",
        F, change(W, 96, "<q", 2),
        "Invalid window ordering"
    ),
    (
        "Window reserved field",
        F, change(W, 92, "<I", 1),
        "Invalid reserved field"
    ),
    (
        "Incorrect flow timestamp",
        change(F, 64, "<q", 5000), W,
        "Incorrect window membership"
    ),
    (
        "Negative duration",
        change(F, 72, "<d", -1.0), W,
        "Invalid flow duration"
    ),
    (
        "NaN duration",
        change(F, 72, "<d", float("nan")), W,
        "Invalid flow duration"
    ),
    (
        "Flow reserved bytes",
        change(F, 125, "<B", 1), W,
        "Invalid flow reserved bytes"
    ),
    (
        "Incorrect secondary sorting",
        change(F, 72, "<d", 5.0), W,
        "Invalid secondary sorting order"
    )
]

for name, flows, windows, error in tests:
    run_case(name, flows, windows, error)

print("\n=== Final test summary ===")
print("Valid controls passed: 1/1")
print(f"Invalid inputs rejected: {len(tests)}/{len(tests)}")
print(f"Total tests passed: {len(tests) + 1}/21")
print("INVALID_INPUT_REJECTION_TEST_PASSED")
