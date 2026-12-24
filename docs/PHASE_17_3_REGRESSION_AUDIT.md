# Phase 17.3 — Corrected C++ Regression Audit Report

This document records the bounded PARAM Rudra regression validation executed on the Phase 17.1 corrected C++ implementation (`src/feature_extractor_parallel.cpp`) inside an isolated workspace (`/home/amitkumar/DDoS/phase17_3_regression`), leaving all historical executables, datasets, and `results/` artifacts unchanged.

## 1. Execution Context & SLURM Evidence

| Field | Verified Value |
|---|---|
| SLURM Job ID | `195725` (`ddos_p17_3_reg`) |
| Compute Node | `rdcn20` (`Intel Xeon Gold 6240R`) |
| Partition / Account / QoS | `cpu` / `cdacd` / `chuk_delhi` |
| Allocated Resources | `1` node, `4` CPU cores, `4G` requested RAM, `0` GPUs |
| Compiler / MPI Toolchain | `GCC 12.3.0` (`-O3 -std=c++17 -fopenmp -Wall -Wextra`), `Open MPI 4.1.5` |
| State / Exit Code / Elapsed | `COMPLETED` / `0:0` / `9 s` |
| Regression Suite Failures | `0` (`28` primary regression cases + `2` determinism assertions passed) |
| Standard Error (`p17_3_195725.err`) | Empty (`0` bytes) |
| Remaining Active SLURM Jobs | None (`squeue` empty after completion) |

*Note:* Any SLURM accounting default of `MaxRSS=0` (or unpopulated per-step RSS) reflects scheduler accounting limits and must not be interpreted as zero memory consumption.

## 2. Source, Executable, and Output Provenance

| Artifact | SHA-256 Digest | Status |
|---|---|---|
| Corrected local & transferred `src/feature_extractor_parallel.cpp` | `f2c6fa75dcb2b429ee615a9adcb422c7b7c3034a208dd93bcdd190a3ed6c8cc5` | Preserved unchanged in `src/` & isolated workspace |
| Historical remote `/home/amitkumar/DDoS/src/feature_extractor_parallel.cpp` | `251541bd9ce101e3aeeaeba2c6fd3e694ba8f171e585f30d1bfaab473c633b37` | Preserved untouched on cluster |
| Corrected isolated `bin/feature_extractor_omp` | `f344d7fbd5d2b3f49a51ab59bc5876e52a6ea6251c6bc6ef1588baaad2da8342` | Built isolated; historical binary untouched |
| Corrected isolated `bin/feature_extractor_hybrid` | `be6b123e53310fbc84c44a17890596678ee5ca2e20636235b57152f96f78a1cc` | Built isolated; historical binary untouched |
| Historical reference `logs/pilot_features_195650.csv` & all `8` positive CSVs | `a6b781ef9e834266b8efef466c78806cdcbc7f67aa0785c1d40e4d98717dcd03` | Byte-for-byte identical across all `416` windows |
| Monitored historical cluster files (`pre_manifest.sha256`, `158` files) | Matched pre- vs post-execution | All `158/158` files unchanged |

## 3. Regression Test Matrix (`phase17_3_suite.py`)

### A. Positive Regression Executions (`8/8` Passed) & Determinism (`2/2` Passed)
All runs processed the complete pilot dataset (`data/pilot/flows.bin` & `windows.bin`: `200,433` flows across `416` nonempty windows, `36` output columns, built-in C++ unit tests enabled) and produced CSV outputs **byte-identical (`a6b781ef...`)** to historical `logs/pilot_features_195650.csv` and to corrected `P01_seq_1t` (`0` integer/float mismatches, `0` duplicates, `0` non-finite values):

| ID | Configuration | Mode / Binding | Reference Parity & Checksum |
|---|---|---|---|
| `P01_seq_1t` | Sequential, `1` thread | `--mode seq --threads 1` | `PASS` — SHA-256 `a6b781ef...` |
| `P02_omp_4t_dynamic` | OpenMP, `4` threads, `dynamic, chunk=4` | `--mode omp --threads 4 --schedule dynamic --chunk 4` | `PASS` — SHA-256 `a6b781ef...` |
| `P03_omp_4t_static` | OpenMP, `4` threads, `static, chunk=4` | `--mode omp --threads 4 --schedule static --chunk 4` | `PASS` — SHA-256 `a6b781ef...` |
| `P04_omp_4t_guided` | OpenMP, `4` threads, `guided, chunk=4` | `--mode omp --threads 4 --schedule guided --chunk 4` | `PASS` — SHA-256 `a6b781ef...` |
| `P05_mpi_4x1` | Pure MPI, `4` ranks × `1` thread | `mpirun --mca pml ucx --mca btl ^openib -np 4 --mode mpi` | `PASS` — SHA-256 `a6b781ef...` |
| `P06_hybrid_2x2` | Hybrid, `2` ranks × `2` threads (`slot:pe=2`) | `mpirun ... -np 2 --mode hybrid --threads 2 --schedule dynamic --chunk 4` | `PASS` — SHA-256 `a6b781ef...` |
| `P07_omp_4t_dynamic_rep2` | Repeat of `P02` | Determinism check (`P02 == P07`) | `PASS` — byte-identical (`a6b781ef...`) |
| `P08_hybrid_2x2_rep2` | Repeat of `P06` | Determinism check (`P06 == P08`) | `PASS` — byte-identical (`a6b781ef...`) |

### B. Invalid CLI Regression Tests (`13/13` Passed)
Every invalid invocation returned a nonzero exit status within timeout (`15 s`), emitted an explicit diagnostic error, suppressed success markers, created no partial output CSV, and exited without MPI hangs:

- `C01_missing_val_threads`: trailing `--threads` without value
- `C02_unknown_flag`: `--badflag`
- `C03_invalid_mode`: `--mode gpu`
- `C04_invalid_schedule`: `--schedule auto`
- `C05_nonnumeric_threads`: `--threads 4abc`
- `C06_zero_chunk`: `--chunk 0`
- `C07_negative_threads`: `--threads -2`
- `C08_overflow_threads`: `--threads 999999999999`
- `C09_seq_with_threads4`: `--mode seq --threads 4`
- `C10_mpi_with_threads2`: `--mode mpi --threads 2`
- `C11_omp_bin_mpi_mode`: non-MPI binary invoked with `--mode mpi`
- `C12_multirank_seq_mode`: `mpirun -np 2` hybrid binary invoked with `--mode seq`
- `C13_multirank_invalid_chunk`: `mpirun -np 2` hybrid binary invoked with `--chunk 0` (collective CLI sync check)

### C. Malformed Binary Inputs (`5/5`) & Stage-2 Worker Error Propagation (`2/2`)
All tests ran on isolated copies inside `phase17_3_regression/work/malformed/` (cleaned after test completion), leaving `data/pilot/` untouched:

- **Stage-1 header/index rejection (`5/5`):** `M01_stage1_missing_file`, `M02_stage1_trunc_flows`, `M03_stage1_trunc_windows`, `M04_stage1_bad_magic`, `M05_stage1_bad_offset`.
- **Stage-2 worker-side OpenMP/Hybrid error propagation (`2/2`):**
  - `M06_worker_omp_4t` (`feature_extractor_omp --mode omp --threads 4` on `worker_err_flows.bin` containing valid headers/window index and `duration_ms = -1.0` injected across multiple flow offsets).
  - `M07_worker_hybrid_2x2` (`mpirun -np 2 feature_extractor_hybrid --mode hybrid --threads 2` on `worker_err_flows.bin`).
  - Both caught `"Invalid flow duration"` inside Stage-2 OpenMP worker regions, synchronized error state via `std::atomic<bool>` / `record_error` and `MPI_Allreduce`, exited nonzero within `20 s`, and exhibited zero deadlocks or hangs.

## 4. Preserved Regression Harness Scripts in Repository

| File Path | Size | SHA-256 Digest |
|---|---|---|
| `src/regression_phase17_3/run_phase17_3.slurm` | `1,128` bytes | `e57557176fe0973bb369808197ea5acecb76d1298c665c87d8db63f78cd26964` |
| `src/regression_phase17_3/phase17_3_suite.py` | `13,348` bytes | `5a4be93a02a7ae23de6203730ec5aff7ee5124364b13b06d5d721e380887057d` |

## 5. Conclusions & Scientific Boundaries

- **Upgraded engineering confidence:** Phase 17.1 concurrency and strict CLI fixes in `src/feature_extractor_parallel.cpp` compiled cleanly under GCC `12.3.0` / OpenMPI `4.1.5` and passed all `28` regression cases plus `2` determinism checks on single-node compute hardware (`rdcn20`) with exact byte-for-byte parity against the historical pilot reference.
- **Scope boundaries:**
  1. Single-node (`4`-CPU) pilot regression (`416` windows) does **not** constitute new full-dataset (`89.43M`-flow) benchmarking or multi-node regression testing; historical `eee24c2` full-dataset timings remain historical.
  2. Passing targeted error-injection tests demonstrates correct error handling for the exercised worker/CLI failure modes, not a formal proof that every conceivable concurrency edge case has been eliminated.
  3. Live **Streamlit 1.32.0** execution on cluster, **browser visual inspection** (`http://127.0.0.1:8501`), and independent verification of the **`2` remote unselected RF checkpoints** on PARAM Rudra remain pending.
