import csv
import math
import struct
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path.home() / "DDoS"

FLOW_FILE = ROOT / "data/pilot/flows.bin"
WINDOW_FILE = ROOT / "data/pilot/windows.bin"
LABEL_FILE = ROOT / "data/pilot/window_labels.parquet"

FEATURE_FILE = ROOT / "logs/pilot_features_195650.csv"
GRAPH_FILE = ROOT / "logs/pilot_graph_summary_195648.csv"

HEADER = struct.Struct("<8sIIIIQQI20s")
FLOW = struct.Struct("<qdQQQQIIHHB3x")
WINDOW = struct.Struct("<qQQII")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_header(file, magic, record_size):
    h = HEADER.unpack(file.read(HEADER.size))

    check(h[0] == magic, "Invalid magic")
    check(h[1] == 1, "Invalid version")
    check(h[2] == 64, "Invalid header size")
    check(h[3] == record_size, "Invalid record size")
    check(h[4] == 0x01020304, "Invalid endianness")
    check(h[6] == 5000, "Invalid window size")
    check(h[8] == bytes(20), "Invalid reserved header")

    return h[5], h[7]


def distribution(counts):
    total = sum(counts.values())

    if not total:
        return 0.0, 0.0

    probabilities = [
        count / total for count in counts.values()
    ]

    entropy = -math.fsum(
        p * math.log2(p) for p in probabilities
    )

    return entropy, max(probabilities)


def reference_features(flows):
    sources = Counter()
    destinations = Counter()

    nodes = set()
    edges = defaultdict(lambda: [0, 0, 0])

    packets = []
    byte_counts = []
    durations = []

    loop_flows = 0
    loop_packets = 0
    loop_bytes = 0

    for flow in flows:
        ts, duration, p1, p2, b1, b2, src, dst, sp, dp, proto = flow

        p = p1 + p2
        b = b1 + b2

        sources[src] += 1
        destinations[dst] += 1

        nodes.update((src, dst))

        packets.append(p)
        byte_counts.append(b)
        durations.append(duration)

        if src == dst:
            loop_flows += 1
            loop_packets += p
            loop_bytes += b
            continue

        edge = edges[(src, dst)]

        edge[0] += 1
        edge[1] += p
        edge[2] += b

    n = len(nodes)
    e = len(edges)

    indegree = dict.fromkeys(nodes, 0)
    outdegree = dict.fromkeys(nodes, 0)

    in_packets = dict.fromkeys(nodes, 0)
    out_packets = dict.fromkeys(nodes, 0)

    in_bytes = dict.fromkeys(nodes, 0)
    out_bytes = dict.fromkeys(nodes, 0)

    for (src, dst), (count, p, b) in edges.items():
        outdegree[src] += 1
        indegree[dst] += 1

        out_packets[src] += p
        in_packets[dst] += p

        out_bytes[src] += b
        in_bytes[dst] += b

    source_entropy, source_concentration = distribution(sources)

    destination_entropy, destination_concentration = (
        distribution(destinations)
    )

    features = {
        "unique_sources": len(sources),
        "unique_destinations": len(destinations),
        "node_count": n,
        "edge_count": e,

        "mean_in_degree": statistics.mean(indegree.values()),
        "mean_out_degree": statistics.mean(outdegree.values()),

        "max_in_degree": max(indegree.values()),
        "max_out_degree": max(outdegree.values()),

        "std_in_degree": statistics.pstdev(indegree.values()),
        "std_out_degree": statistics.pstdev(outdegree.values()),

        "density": e / (n * (n - 1)) if n > 1 else 0.0,

        "mean_in_packets": statistics.mean(in_packets.values()),
        "mean_out_packets": statistics.mean(out_packets.values()),

        "max_in_packets": max(in_packets.values()),
        "max_out_packets": max(out_packets.values()),

        "mean_in_bytes": statistics.mean(in_bytes.values()),
        "mean_out_bytes": statistics.mean(out_bytes.values()),

        "max_in_bytes": max(in_bytes.values()),
        "max_out_bytes": max(out_bytes.values()),

        "source_entropy": source_entropy,
        "destination_entropy": destination_entropy,

        "source_concentration": source_concentration,
        "destination_concentration": destination_concentration,

        "flow_count": len(flows),

        "total_packets": sum(packets),
        "mean_packets": statistics.mean(packets),
        "std_packets": statistics.pstdev(packets),

        "total_bytes": sum(byte_counts),
        "mean_bytes": statistics.mean(byte_counts),
        "std_bytes": statistics.pstdev(byte_counts),

        "mean_duration_ms": statistics.mean(durations),
        "std_duration_ms": statistics.pstdev(durations),
        "max_duration_ms": max(durations)
    }

    graph_summary = {
        "flow_count": len(flows),
        "node_count": n,
        "edge_count": e,
        "graph_flows": sum(w[0] for w in edges.values()),
        "graph_packets": sum(w[1] for w in edges.values()),
        "graph_bytes": sum(w[2] for w in edges.values()),
        "self_loop_flows": loop_flows,
        "self_loop_packets": loop_packets,
        "self_loop_bytes": loop_bytes
    }

    return features, graph_summary


INTEGER_FEATURES = {
    "unique_sources",
    "unique_destinations",
    "node_count",
    "edge_count",
    "max_in_degree",
    "max_out_degree",
    "max_in_packets",
    "max_out_packets",
    "max_in_bytes",
    "max_out_bytes",
    "flow_count",
    "total_packets",
    "total_bytes"
}


def key(row):
    return (
        int(row["dataset_code"]),
        int(row["capture_code"]),
        int(row["window_id"])
    )


def read_csv_index(path):
    with path.open() as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames

    result = {key(row): row for row in rows}

    check(len(result) == len(rows), "Duplicate CSV window keys")

    return result, columns


cpp, columns = read_csv_index(FEATURE_FILE)
graph_cpp, _ = read_csv_index(GRAPH_FILE)

check(len(columns) == 36, "Unexpected feature schema")
check(len(cpp) == 416, "Unexpected feature row count")
check(set(cpp) == set(graph_cpp), "Graph/feature key mismatch")

integer_checks = 0
floating_checks = 0
graph_checks = 0

max_errors = defaultdict(float)

processed = 0
total_packets = 0
total_bytes = 0

seen = set()
expected_offset = 0

with FLOW_FILE.open("rb") as ff, WINDOW_FILE.open("rb") as wf:

    flow_count, dataset = read_header(
        ff, b"DDOSFLW1", FLOW.size
    )

    window_count, window_dataset = read_header(
        wf, b"DDOSWIN1", WINDOW.size
    )

    check(dataset == window_dataset, "Dataset mismatch")

    check(
        FLOW_FILE.stat().st_size == 64 + flow_count * FLOW.size,
        "Flow file size mismatch"
    )

    check(
        WINDOW_FILE.stat().st_size == 64 + window_count * WINDOW.size,
        "Window file size mismatch"
    )

    for _ in range(window_count):
        wid, offset, count, capture, reserved = WINDOW.unpack(
            wf.read(WINDOW.size)
        )

        check(reserved == 0, "Invalid window reserved field")
        check(count > 0, "Empty window")
        check(offset == expected_offset, "Non-contiguous offset")
        check(offset + count <= flow_count, "Window out of bounds")

        k = (dataset, capture, wid)

        check(k not in seen, "Duplicate binary window key")
        check(k in cpp, "Missing feature window")

        seen.add(k)

        ff.seek(64 + offset * FLOW.size)

        raw = ff.read(count * FLOW.size)

        check(len(raw) == count * FLOW.size, "Truncated flow data")

        flows = list(FLOW.iter_unpack(raw))

        check(
            all(flow[0] // 5000 == wid for flow in flows),
            "Invalid window membership"
        )

        check(
            all(
                math.isfinite(flow[1]) and flow[1] >= 0
                for flow in flows
            ),
            "Invalid flow duration"
        )

        ref, graph_ref = reference_features(flows)

        check(
            set(columns) == set(ref) | {
                "dataset_code", "capture_code", "window_id"
            },
            "Feature names mismatch"
        )

        for name, expected in ref.items():
            if name in INTEGER_FEATURES:
                actual = int(cpp[k][name])

                check(
                    actual == expected,
                    f"{k} {name}: {actual} != {expected}"
                )

                integer_checks += 1

            else:
                actual = float(cpp[k][name])

                check(
                    math.isfinite(actual) and
                    math.isclose(
                        actual,
                        expected,
                        rel_tol=1e-10,
                        abs_tol=1e-8
                    ),
                    f"{k} {name}: {actual} != {expected}"
                )

                max_errors[name] = max(
                    max_errors[name],
                    abs(actual - expected)
                )

                floating_checks += 1

        for name, expected in graph_ref.items():
            actual = int(graph_cpp[k][name])

            check(
                actual == expected,
                f"Graph mismatch: {k} {name}"
            )

            graph_checks += 1

        processed += count
        total_packets += ref["total_packets"]
        total_bytes += ref["total_bytes"]

        expected_offset += count

check(seen == set(cpp), "Window coverage mismatch")
check(processed == flow_count, "Flow coverage mismatch")

check(integer_checks + floating_checks == 416 * 33,
      "Unexpected comparison count")

print("=== Independent feature comparison ===")

print("Windows:", len(seen))
print("Flows:", processed)
print("Integer comparisons:", integer_checks)
print("Floating-point comparisons:", floating_checks)
print("Total feature comparisons:", integer_checks + floating_checks)
print("Graph summary comparisons:", graph_checks)

print("\n=== Maximum absolute numerical errors ===")

for name, error in sorted(max_errors.items()):
    print(f"{name}: {error:.12g}")

print("\nINDEPENDENT_FEATURE_COMPARISON_PASSED")
print("INDEPENDENT_GRAPH_SUMMARY_COMPARISON_PASSED")


# Verify label alignment without using labels as predictors.

labels = pq.read_table(LABEL_FILE).to_pylist()

capture_codes = {
    "01-12": 0,
    "03-11": 1,
    "NF-CICIDS2018-v3": 2
}

label_keys = set()
label_counts = Counter()

for row in labels:
    k = (
        dataset,
        capture_codes[row["capture_id"]],
        row["window_id"]
    )

    check(k not in label_keys, "Duplicate label key")
    check(k in cpp, "Missing feature for label")

    check(
        int(cpp[k]["flow_count"]) == row["flow_count"],
        "Label flow count mismatch"
    )

    label_keys.add(k)
    label_counts[row["window_label"]] += 1

check(label_keys == seen, "Label coverage mismatch")

print("\n=== Ground truth alignment ===")
print("Label rows:", len(labels))
print("Benign windows:", label_counts[0])
print("DDoS windows:", label_counts[1])

print("\n=== Traffic conservation ===")
print("Total flows:", processed)
print("Total packets:", total_packets)
print("Total bytes:", total_bytes)

check(processed == 200433, "Unexpected pilot flow count")
check(total_packets == 525996, "Unexpected pilot packet count")
check(total_bytes == 172284385, "Unexpected pilot byte count")

print("\nGROUND_TRUTH_ALIGNMENT_PASSED")
print("STEP_7_8_VALIDATION_PASSED")
