#!/usr/bin/env python3
"""Extract two small verified communication graphs (1 benign, 1 DDoS) directly from
the existing pilot binary files (data/pilot/flows.bin, windows.bin, window_labels.parquet).
Never invents edges from aggregate features.
"""
import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

CAPTURE_MAP = {"01-12": 0, "03-11": 1, "NF-CICIDS2018-v3": 2}
HEADER_FMT = "<8sIIIIQQI20s"
WIN_FMT = "<qQQII"
FLOW_FMT = "<qdQQQQIIHHB3s"


def ip_str(ip_int):
    return f"{(ip_int >> 24) & 255}.{(ip_int >> 16) & 255}.{(ip_int >> 8) & 255}.{ip_int & 255}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    pdir = Path(args.pilot_dir)
    lbl = pq.read_table(pdir / "window_labels.parquet").to_pylist()
    label_map = {(CAPTURE_MAP[r["capture_id"]], r["window_id"]): r["window_label"] for r in lbl}

    with open(pdir / "windows.bin", "rb") as wf:
        w_hdr = struct.unpack(HEADER_FMT, wf.read(64))
        n_win = w_hdr[5]
        windows = [struct.unpack(WIN_FMT, wf.read(32)) for _ in range(n_win)]

    # Pick one compact benign window (5-250 flows, >=3 unique edges) and one DDoS window (20-500 flows, >=3 unique edges)
    chosen = {}
    with open(pdir / "flows.bin", "rb") as ff:
        ff.read(64)  # skip header
        for label_target, name, lo, hi in [(0, "benign_sample", 10, 400), (1, "ddos_sample", 30, 1200)]:
            best = None
            for wid, off, fcnt, ccode, _ in windows:
                if label_map.get((ccode, wid)) != label_target:
                    continue
                if not (lo <= fcnt <= hi):
                    continue
                ff.seek(64 + off * 64)
                edges = defaultdict(lambda: [0, 0, 0])
                nodes = set()
                self_loops = 0
                for _ in range(fcnt):
                    rec = struct.unpack(FLOW_FMT, ff.read(64))
                    p1, p2, b1, b2, src, dst = rec[2], rec[3], rec[4], rec[5], rec[6], rec[7]
                    nodes.add(src)
                    nodes.add(dst)
                    if src == dst:
                        self_loops += 1
                    else:
                        e = edges[(src, dst)]
                        e[0] += 1
                        e[1] += p1 + p2
                        e[2] += b1 + b2
                if len(edges) >= 3 and len(edges) <= 60:
                    best = (wid, ccode, fcnt, nodes, edges, self_loops)
                    break
            if best:
                wid, ccode, fcnt, nodes, edges, self_loops = best
                # Anonymize raw IPv4 addresses into compact readable labels (IP_01, IP_02, ...)
                node_list = sorted(nodes)
                id_map = {ip: f"n{i+1}" for i, ip in enumerate(node_list)}
                edge_list = [
                    {
                        "src": id_map[s],
                        "dst": id_map[d],
                        "flows": int(w[0]),
                        "packets": int(w[1]),
                        "bytes": int(w[2]),
                    }
                    for (s, d), w in sorted(edges.items(), key=lambda kv: -kv[1][0])
                ]
                chosen[name] = {
                    "window_id": int(wid),
                    "capture_code": int(ccode),
                    "window_label": int(label_target),
                    "flow_count": int(fcnt),
                    "node_count": int(len(nodes)),
                    "edge_count": int(len(edges)),
                    "self_loop_flows": int(self_loops),
                    "density": float(len(edges) / (len(nodes) * (len(nodes) - 1))) if len(nodes) > 1 else 0.0,
                    "nodes": [id_map[ip] for ip in node_list],
                    "edges": edge_list,
                    "note": "Real verified edges from data/pilot/flows.bin; IPv4 endpoints relabeled n1..nK for clean visualization.",
                }

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chosen, indent=2))
    print(f"Extracted {len(chosen)} verified pilot graph sample(s) to {out}")
    for k, v in chosen.items():
        print(f"  {k}: window_id={v['window_id']} flows={v['flow_count']} nodes={v['node_count']} edges={v['edge_count']} self_loops={v['self_loop_flows']}")


if __name__ == "__main__":
    main()
