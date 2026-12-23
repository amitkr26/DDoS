#!/usr/bin/env python3
"""Compare candidate feature CSV against a verified reference CSV.
Checks exact metadata/integer equality and tight floating-point tolerance.
"""
import csv
import math
import sys

META_AND_INT = {
    "dataset_code", "capture_code", "window_id",
    "unique_sources", "unique_destinations", "node_count", "edge_count",
    "max_in_degree", "max_out_degree",
    "max_in_packets", "max_out_packets",
    "max_in_bytes", "max_out_bytes",
    "flow_count", "total_packets", "total_bytes",
}

def main():
    if len(sys.argv) != 3:
        print("Usage: compare_features.py reference.csv candidate.csv", file=sys.stderr)
        sys.exit(2)

    ref_path, cand_path = sys.argv[1], sys.argv[2]
    rows = 0
    max_abs = 0.0
    max_rel = 0.0
    max_col = ""
    int_mismatches = 0
    float_mismatches = 0

    with open(ref_path, newline="") as f_ref, open(cand_path, newline="") as f_cand:
        r_ref = csv.DictReader(f_ref)
        r_cand = csv.DictReader(f_cand)
        if r_ref.fieldnames != r_cand.fieldnames:
            raise RuntimeError(f"Header mismatch:\n  ref:  {r_ref.fieldnames}\n  cand: {r_cand.fieldnames}")
        cols = r_ref.fieldnames
        if len(cols) != 36:
            raise RuntimeError(f"Expected 36 columns, got {len(cols)}")

        for a, b in zip(r_ref, r_cand):
            rows += 1
            for c in cols:
                if c in META_AND_INT:
                    if int(a[c]) != int(b[c]):
                        int_mismatches += 1
                        if int_mismatches <= 5:
                            print(f"INT MISMATCH row={rows} col={c} ref={a[c]} cand={b[c]}")
                else:
                    va, vb = float(a[c]), float(b[c])
                    if not (math.isfinite(va) and math.isfinite(vb)):
                        float_mismatches += 1
                        continue
                    diff = abs(va - vb)
                    tol = 1e-12 + 1e-12 * max(abs(va), abs(vb))
                    rel = diff / max(abs(va), abs(vb), 1e-30)
                    if diff > max_abs:
                        max_abs = diff
                        max_col = c
                    if rel > max_rel:
                        max_rel = rel
                    if diff > tol:
                        float_mismatches += 1
                        if float_mismatches <= 5:
                            print(f"FLOAT MISMATCH row={rows} col={c} ref={va} cand={vb} diff={diff}")

        # Ensure equal row counts
        extra_ref = sum(1 for _ in r_ref)
        extra_cand = sum(1 for _ in r_cand)
        if extra_ref or extra_cand:
            raise RuntimeError(f"Row count mismatch: extra_ref={extra_ref}, extra_cand={extra_cand}")

    print(f"Rows compared: {rows}")
    print(f"Integer/metadata mismatches: {int_mismatches}")
    print(f"Float mismatches (>1e-12 tol): {float_mismatches}")
    print(f"Max float abs diff: {max_abs:.3e} (col={max_col})")
    print(f"Max float rel diff: {max_rel:.3e}")

    if int_mismatches or float_mismatches:
        sys.exit(1)
    print("FEATURE_COMPARISON_PASSED")

if __name__ == "__main__":
    main()
