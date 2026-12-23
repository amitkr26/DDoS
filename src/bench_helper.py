#!/usr/bin/env python3
"""Run one benchmark command, parse C++ METRIC line, and append a clean CSV row.
Fixes the historical quoted-column bug by writing each metadata field separately.
"""
import csv
import os
import re
import resource
import subprocess
import sys
import time

FIELDS = [
    "job_id", "dataset", "mode", "alloc_nodes", "ranks", "threads", "total_cpus",
    "schedule", "repeat", "stage",
    "wall_seconds", "user_seconds", "system_seconds", "max_rss_kib", "rss_scope",
    "read_index_s", "compute_s", "comm_s", "write_s", "cpp_total_s",
    "imbalance_ratio", "min_rank_flows", "max_rank_flows",
    "unique_nodes", "mpi_thread_level", "windows", "flows", "host", "rc",
]

def main():
    if len(sys.argv) < 12 or "--" not in sys.argv:
        print(
            "Usage: bench_helper.py timings.csv job_id dataset mode alloc_nodes "
            "ranks threads schedule repeat stage rss_scope -- cmd...",
            file=sys.stderr,
        )
        sys.exit(2)

    sep = sys.argv.index("--")
    meta = sys.argv[1:sep]
    cmd = sys.argv[sep + 1:]

    (
        timings_path, job_id, dataset, mode, alloc_nodes,
        ranks, threads, schedule, repeat, stage, rss_scope,
    ) = meta

    write_header = not os.path.exists(timings_path) or os.path.getsize(timings_path) == 0

    start_wall = time.perf_counter()
    start_ru = resource.getrusage(resource.RUSAGE_CHILDREN)

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    end_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    end_wall = time.perf_counter()

    # Forward key summary/error lines to SLURM log
    for line in proc.stdout.splitlines():
        if (
            line.startswith("METRIC ")
            or line.startswith("RANK=")
            or line.startswith("ERROR")
            or line.startswith("===")
            or line.startswith("Mode:")
            or line.startswith("Windows:")
            or line.startswith("Flows:")
            or line.startswith("Total ")
            or "PASSED" in line
        ):
            print(line)

    wall = end_wall - start_wall
    user_s = end_ru.ru_utime - start_ru.ru_utime
    sys_s = end_ru.ru_stime - start_ru.ru_stime
    # Note: ru_maxrss is cumulative high-water mark for children of this Python process.
    max_rss = end_ru.ru_maxrss if rss_scope == "process_hwm" else ""

    metrics = {}
    for line in proc.stdout.splitlines():
        if line.startswith("METRIC "):
            for tok in line[7:].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    metrics[k] = v

    row = {
        "job_id": job_id,
        "dataset": dataset,
        "mode": metrics.get("mode", mode),
        "alloc_nodes": alloc_nodes,
        "ranks": metrics.get("ranks", ranks),
        "threads": metrics.get("threads", threads),
        "total_cpus": metrics.get("total_cpus", str(int(ranks) * int(threads))),
        "schedule": metrics.get("schedule", schedule),
        "repeat": repeat,
        "stage": stage,
        "wall_seconds": f"{wall:.6f}",
        "user_seconds": f"{user_s:.6f}",
        "system_seconds": f"{sys_s:.6f}",
        "max_rss_kib": str(max_rss),
        "rss_scope": rss_scope,
        "read_index_s": metrics.get("read_index_s", ""),
        "compute_s": metrics.get("compute_s", ""),
        "comm_s": metrics.get("comm_s", ""),
        "write_s": metrics.get("write_s", ""),
        "cpp_total_s": metrics.get("total_s", ""),
        "imbalance_ratio": metrics.get("imbalance_ratio", ""),
        "min_rank_flows": metrics.get("min_rank_flows", ""),
        "max_rank_flows": metrics.get("max_rank_flows", ""),
        "unique_nodes": metrics.get("unique_nodes", "1"),
        "mpi_thread_level": metrics.get("mpi_thread_level", "0"),
        "windows": metrics.get("windows", ""),
        "flows": metrics.get("flows", ""),
        "host": metrics.get("host", ""),
        "rc": str(proc.returncode),
    }

    with open(timings_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)

    if proc.returncode != 0:
        print(f"COMMAND FAILED (rc={proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        # Print tail of stdout for debugging
        tail = proc.stdout.splitlines()[-30:]
        for line in tail:
            print("  " + line, file=sys.stderr)
    sys.exit(proc.returncode)

if __name__ == "__main__":
    main()
