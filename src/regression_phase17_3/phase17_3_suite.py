#!/usr/bin/env python3
"""Phase 17.3 regression suite executing strictly inside SLURM compute allocation."""
import csv
import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("/home/amitkumar/DDoS")
REG = ROOT / "phase17_3_regression"
BIN_OMP = REG / "bin" / "feature_extractor_omp"
BIN_HYB = REG / "bin" / "feature_extractor_hybrid"
PILOT_FLOWS = ROOT / "data" / "pilot" / "flows.bin"
PILOT_WINDOWS = ROOT / "data" / "pilot" / "windows.bin"
HIST_REF = ROOT / "logs" / "pilot_features_195650.csv"
CMP_SCRIPT = ROOT / "src" / "compare_features.py"
PYTHON = "/home/apps/anaconda3/bin/python"
WORK = REG / "work"
WORK.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, env_extra=None, timeout=30):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        dt = time.perf_counter() - t0
        return res.returncode, res.stdout, res.stderr, dt, False
    except subprocess.TimeoutExpired as exc:
        dt = time.perf_counter() - t0
        out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -999, out, err, dt, True


def verify_csv_structure(csv_path: Path):
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames
        rows = list(reader)
    assert len(cols) == 36, f"Expected 36 columns, got {len(cols)}"
    assert len(rows) == 416, f"Expected 416 windows, got {len(rows)}"
    seen = set()
    total_flows = 0
    for idx, row in enumerate(rows):
        key = (int(row["dataset_code"]), int(row["capture_code"]), int(row["window_id"]))
        assert key not in seen, f"Duplicate key at row {idx}: {key}"
        seen.add(key)
        total_flows += int(row["flow_count"])
        for c in cols:
            v = float(row[c])
            assert math.isfinite(v), f"Non-finite value col={c} row={idx}: {row[c]}"
    assert total_flows == 200433, f"Expected 200433 flows, got {total_flows}"


def compare_csv(ref_path: Path, cand_path: Path):
    rc, out, err, _, timed_out = run_cmd([PYTHON, "-B", str(CMP_SCRIPT), str(ref_path), str(cand_path)], timeout=20)
    assert not timed_out and rc == 0, f"compare_features failed ({ref_path.name} vs {cand_path.name}): rc={rc}\n{out}\n{err}"
    return " | ".join(l.strip() for l in out.splitlines() if l.strip())


def main():
    failures = []
    assert BIN_OMP.is_file() and BIN_HYB.is_file(), "Missing compiled executables in phase17_3_regression/bin"
    assert PILOT_FLOWS.is_file() and PILOT_WINDOWS.is_file() and HIST_REF.is_file(), "Missing pilot reference files"

    print("=== A. POSITIVE REGRESSION MATRIX ===")
    mpi_base = ["mpirun", "--mca", "pml", "ucx", "--mca", "btl", "^openib", "--bind-to", "core"]
    seq_csv = WORK / "pos_seq_1t.csv"
    pos_cases = [
        ("P01_seq_1t", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_seq_1t.csv"), "--mode", "seq", "--threads", "1"], {"OMP_NUM_THREADS": "1"}, WORK / "pos_seq_1t.csv"),
        ("P02_omp_4t_dynamic", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_omp_dyn.csv"), "--mode", "omp", "--threads", "4", "--schedule", "dynamic", "--chunk", "4"], {"OMP_NUM_THREADS": "4"}, WORK / "pos_omp_dyn.csv"),
        ("P03_omp_4t_static", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_omp_stat.csv"), "--mode", "omp", "--threads", "4", "--schedule", "static", "--chunk", "4"], {"OMP_NUM_THREADS": "4"}, WORK / "pos_omp_stat.csv"),
        ("P04_omp_4t_guided", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_omp_guid.csv"), "--mode", "omp", "--threads", "4", "--schedule", "guided", "--chunk", "4"], {"OMP_NUM_THREADS": "4"}, WORK / "pos_omp_guid.csv"),
        ("P05_mpi_4x1", mpi_base + ["--map-by", "slot:pe=1", "-np", "4", "-x", "OMP_NUM_THREADS", str(BIN_HYB), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_mpi_4x1.csv"), "--mode", "mpi", "--threads", "1"], {"OMP_NUM_THREADS": "1"}, WORK / "pos_mpi_4x1.csv"),
        ("P06_hybrid_2x2", mpi_base + ["--map-by", "slot:pe=2", "-np", "2", "-x", "OMP_NUM_THREADS", "-x", "OMP_PROC_BIND", "-x", "OMP_PLACES", str(BIN_HYB), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_hyb_2x2.csv"), "--mode", "hybrid", "--threads", "2", "--schedule", "dynamic", "--chunk", "4"], {"OMP_NUM_THREADS": "2", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, WORK / "pos_hyb_2x2.csv"),
        ("P07_omp_4t_dynamic_rep2", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_omp_dyn_rep2.csv"), "--mode", "omp", "--threads", "4", "--schedule", "dynamic", "--chunk", "4"], {"OMP_NUM_THREADS": "4"}, WORK / "pos_omp_dyn_rep2.csv"),
        ("P08_hybrid_2x2_rep2", mpi_base + ["--map-by", "slot:pe=2", "-np", "2", "-x", "OMP_NUM_THREADS", "-x", "OMP_PROC_BIND", "-x", "OMP_PLACES", str(BIN_HYB), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(WORK / "pos_hyb_2x2_rep2.csv"), "--mode", "hybrid", "--threads", "2", "--schedule", "dynamic", "--chunk", "4"], {"OMP_NUM_THREADS": "2", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, WORK / "pos_hyb_2x2_rep2.csv"),
    ]

    pos_hashes = {}
    for name, cmd, env_x, out_csv in pos_cases:
        if out_csv.exists():
            out_csv.unlink()
        rc, out, err, dt, to = run_cmd(cmd, env_extra=env_x, timeout=45)
        try:
            assert not to, f"Timed out ({dt:.2f}s)"
            assert rc == 0, f"rc={rc} err={err}"
            assert "COMPLETE_FEATURE_UNIT_TESTS_PASSED" in out, "C++ built-in unit tests did not pass"
            assert "PARALLEL_FEATURE_EXTRACTION_PASSED" in out, "Extraction marker missing"
            verify_csv_structure(out_csv)
            cmp_hist = compare_csv(HIST_REF, out_csv)
            cmp_seq = compare_csv(seq_csv, out_csv)
            h = sha256_file(out_csv)
            pos_hashes[name] = h
            print(f"[PASS] {name} | rc=0 | {dt:.3f}s | sha256={h[:16]} | vs_hist=[{cmp_hist}] | vs_seq=[{cmp_seq}]")
        except Exception as e:
            failures.append((name, str(e)))
            print(f"[FAIL] {name}: {e}\nSTDOUT:{out}\nSTDERR:{err}")

    for r1, r2 in [("P02_omp_4t_dynamic", "P07_omp_4t_dynamic_rep2"), ("P06_hybrid_2x2", "P08_hybrid_2x2_rep2")]:
        if pos_hashes.get(r1) and pos_hashes.get(r1) == pos_hashes.get(r2):
            print(f"[PASS] DETERMINISM {r1} == {r2} ({pos_hashes[r1]})")
        else:
            failures.append((f"DET_{r1}", f"{pos_hashes.get(r1)} != {pos_hashes.get(r2)}"))
            print(f"[FAIL] DETERMINISM {r1} != {r2}")

    print("\n=== B. INVALID CLI REGRESSION TESTS ===")
    dummy_out = WORK / "cli_should_not_exist.csv"
    cli_cases = [
        ("C01_missing_val_threads", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--threads"], "Missing value"),
        ("C02_unknown_flag", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--badflag"], "Unknown option"),
        ("C03_invalid_mode", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--mode", "gpu"], "Invalid --mode"),
        ("C04_invalid_schedule", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--schedule", "auto"], "Invalid --schedule"),
        ("C05_nonnumeric_threads", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--threads", "4abc"], "Invalid integer"),
        ("C06_zero_chunk", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--chunk", "0"], "out of range"),
        ("C07_negative_threads", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--threads", "-2"], "Invalid integer"),
        ("C08_overflow_threads", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--threads", "999999999999"], "out of range"),
        ("C09_seq_with_threads4", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--mode", "seq", "--threads", "4"], "--threads > 1"),
        ("C10_mpi_with_threads2", [str(BIN_HYB), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--mode", "mpi", "--threads", "2"], "--threads > 1"),
        ("C11_omp_bin_mpi_mode", [str(BIN_OMP), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--mode", "mpi"], "-DUSE_MPI"),
        ("C12_multirank_seq_mode", mpi_base + ["-np", "2", str(BIN_HYB), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--mode", "seq"], "multiple MPI ranks"),
        ("C13_multirank_invalid_chunk", mpi_base + ["-np", "2", str(BIN_HYB), str(PILOT_FLOWS), str(PILOT_WINDOWS), str(dummy_out), "--chunk", "0"], "out of range"),
    ]
    for name, cmd, exp_err in cli_cases:
        if dummy_out.exists():
            dummy_out.unlink()
        rc, out, err, dt, to = run_cmd(cmd, env_extra={"OMP_NUM_THREADS": "1"}, timeout=15)
        ok = (not to) and (rc != 0) and (exp_err in err) and ("PASSED" not in out) and (not dummy_out.exists())
        status = "PASS" if ok else "FAIL"
        last_err = err.strip().splitlines()[-1] if err.strip() else ""
        print(f"[{status}] {name} | rc={rc} | timeout={to} | {dt:.3f}s | {last_err}")
        if not ok:
            failures.append((name, f"rc={rc}, to={to}, err={err}"))

    print("\n=== C. MALFORMED INPUT & WORKER-SIDE ERROR TESTS ===")
    bad_dir = WORK / "malformed"
    bad_dir.mkdir(exist_ok=True)
    f_bytes = bytearray(PILOT_FLOWS.read_bytes())
    w_bytes = bytearray(PILOT_WINDOWS.read_bytes())

    trunc_f = bad_dir / "trunc_flows.bin"
    trunc_f.write_bytes(bytes(f_bytes[:-10]))
    trunc_w = bad_dir / "trunc_windows.bin"
    trunc_w.write_bytes(bytes(w_bytes[:-10]))
    bad_magic_f = bad_dir / "bad_magic_flows.bin"
    bm = bytearray(f_bytes)
    bm[0:8] = b"BADMAGIC"
    bad_magic_f.write_bytes(bytes(bm))
    bad_off_w = bad_dir / "bad_offset_windows.bin"
    bo = bytearray(w_bytes)
    struct.pack_into("<Q", bo, 72, 1)
    bad_off_w.write_bytes(bytes(bo))

    worker_err_f = bad_dir / "worker_err_flows.bin"
    wf = bytearray(f_bytes)
    for rec_idx in (10, 5000, 35000, 90000, 145000, 190000):
        struct.pack_into("<d", wf, 64 + rec_idx * 64 + 8, -1.0)
    worker_err_f.write_bytes(bytes(wf))

    mal_out = WORK / "mal_out.csv"
    mal_cases = [
        ("M01_stage1_missing_file", [str(BIN_OMP), str(bad_dir / "missing.bin"), str(PILOT_WINDOWS), str(mal_out), "--mode", "seq", "--skip-unit-tests"], {"OMP_NUM_THREADS": "1"}, "Cannot open", "stage1"),
        ("M02_stage1_trunc_flows", [str(BIN_OMP), str(trunc_f), str(PILOT_WINDOWS), str(mal_out), "--mode", "seq", "--skip-unit-tests"], {"OMP_NUM_THREADS": "1"}, "File size mismatch", "stage1"),
        ("M03_stage1_trunc_windows", [str(BIN_OMP), str(PILOT_FLOWS), str(trunc_w), str(mal_out), "--mode", "seq", "--skip-unit-tests"], {"OMP_NUM_THREADS": "1"}, "File size mismatch", "stage1"),
        ("M04_stage1_bad_magic", [str(BIN_OMP), str(bad_magic_f), str(PILOT_WINDOWS), str(mal_out), "--mode", "seq", "--skip-unit-tests"], {"OMP_NUM_THREADS": "1"}, "Invalid magic", "stage1"),
        ("M05_stage1_bad_offset", [str(BIN_OMP), str(PILOT_FLOWS), str(bad_off_w), str(mal_out), "--mode", "seq", "--skip-unit-tests"], {"OMP_NUM_THREADS": "1"}, "Non-contiguous window offset", "stage1"),
        ("M06_worker_omp_4t", [str(BIN_OMP), str(worker_err_f), str(PILOT_WINDOWS), str(mal_out), "--mode", "omp", "--threads", "4", "--schedule", "dynamic", "--chunk", "4", "--skip-unit-tests"], {"OMP_NUM_THREADS": "4"}, "Invalid flow duration", "worker_omp"),
        ("M07_worker_hybrid_2x2", mpi_base + ["--map-by", "slot:pe=2", "-np", "2", "-x", "OMP_NUM_THREADS", "-x", "OMP_PROC_BIND", "-x", "OMP_PLACES", str(BIN_HYB), str(worker_err_f), str(PILOT_WINDOWS), str(mal_out), "--mode", "hybrid", "--threads", "2", "--schedule", "dynamic", "--chunk", "4", "--skip-unit-tests"], {"OMP_NUM_THREADS": "2", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, "Invalid flow duration", "worker_hybrid"),
    ]
    for name, cmd, env_x, exp_err, kind in mal_cases:
        if mal_out.exists():
            mal_out.unlink()
        rc, out, err, dt, to = run_cmd(cmd, env_extra=env_x, timeout=20)
        ok = (not to) and (rc != 0) and (exp_err in err) and ("PASSED" not in out) and (not mal_out.exists())
        status = "PASS" if ok else "FAIL"
        last_err = err.strip().splitlines()[-1] if err.strip() else ""
        print(f"[{status}] {name} ({kind}) | rc={rc} | timeout={to} | {dt:.3f}s | {last_err}")
        if not ok:
            failures.append((name, f"rc={rc}, to={to}, err={err}"))

    shutil.rmtree(bad_dir, ignore_errors=True)

    print(f"\n=== PHASE 17.3 SUITE SUMMARY: failures={len(failures)} ===")
    if failures:
        for f_name, f_msg in failures:
            print(f"  FAILURE {f_name}: {f_msg}")
        sys.exit(1)
    print("PHASE_17_3_REGRESSION_ALL_PASSED")


if __name__ == "__main__":
    main()
