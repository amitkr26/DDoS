# A Scalable Hybrid MPI–OpenMP–GPU Framework for Graph-Based DDoS Detection and Network Traffic Analysis

**Program:** C-DAC Advanced Certificate Course in HPC (AI)  
**Platform:** PARAM Rudra, C-DAC Delhi (Intel Xeon Gold 6240R CPU nodes, NVIDIA A100 80GB PCIe GPU)  
**Scope:** Offline/replay-based network traffic analysis (not a live packet-capture or real-time mitigation deployment)

---

## Abstract

This project designs, implements, verifies, and benchmarks a hybrid MPI–OpenMP–GPU framework for graph-based Distributed Denial-of-Service (DDoS) detection over large-scale network flow datasets (**90,543,166 raw flows; 89,431,893 cleaned flows; 82,525 five-second temporal windows**). Rather than using Graph Neural Networks, each five-second window is converted into a directed weighted IPv4 communication graph and summarized into engineered graph-level and flow-level traffic fingerprints. A single shared C++17 implementation (`src/feature_extractor_parallel.cpp`) executes sequentially, with OpenMP, with MPI, and in hybrid MPI+OpenMP mode while reusing the validated sequential baseline functions verbatim. Every parallel mode matches the verified sequential reference bit-for-bit (`0` integer mismatches, `0.000e+00` maximum floating-point difference, identical SHA-256 checksums on both complete production datasets).

On CIC-DDoS2019 (69.9M flows), 48-thread OpenMP achieves **22.81× end-to-end speedup** (`8.427 s → 0.369 s`, **189.3M flows/s**), while two-node hybrid MPI+OpenMP (8 ranks × 10 threads = 80 CPUs) reaches **58.33× compute-only speedup** (`8.323 s → 0.143 s`). Dynamic scheduling outperforms static and guided scheduling by **6.9×** at 16 threads due to heavy window-size skew. Under strict leakage-safe bidirectional leave-one-capture-out validation on CIC-DDoS2019, combining flow and graph features improves F1 and PR-AUC across all three model families (Logistic Regression, Random Forest, and PyTorch MLP), with **Random Forest (combined, 24 features)** selected strictly by internal validation (mean F1 = **0.9233**, PR-AUC = **0.9706**). On the untouched external NF-CSE-CIC-IDS2018-v3 dataset (53,799 eligible windows; 3.19% DDoS), all models exhibit severe cross-dataset false-positive rates under raw unnormalized graph scale due to a **32.5× benign node-count shift** and **26× class-prior shift**; flow-only PyTorch MLP retains the highest external ranking performance (PR-AUC = **0.5448**, F1 = **0.1723**). On the NVIDIA A100 80GB PCIe GPU (PyTorch 2.2.1), small-batch MLP inference is faster on CPU due to host–device transfer overhead, crossing over at full batch (53,799 windows) where GPU delivers **6.68× compute speedup** (`2.546 ms → 0.381 ms`) and **1.64× end-to-end speedup** (**34.12M windows/s**).

---

## 1. Problem Statement and Objectives

Traditional flow-based DDoS detectors examine isolated flow statistics and ignore collective host communication patterns. Conversely, processing tens of millions of flows sequentially creates a computational bottleneck during dataset auditing, window aggregation, and graph feature extraction.

**Objectives achieved:**
1. Preserve and reuse verified preprocessing, windowing, binary storage (`DDOSFLW1`/`DDOSWIN1`), and sequential baseline feature extraction across all 89,431,893 cleaned flows.
2. Implement OpenMP, MPI, and hybrid MPI+OpenMP execution over the exact same validated graph algorithms with deterministic output ordering and bit-for-bit verification.
3. Evaluate three supervised classifiers (Logistic Regression, Random Forest, and PyTorch MLP) across three feature sets (flow-only, graph-only, combined) using leakage-safe internal validation and untouched external testing.
4. Benchmark actual CPU scaling (single-node and multi-node) and actual PyTorch MLP execution on CPU versus an NVIDIA A100 80GB PCIe GPU.
5. Deliver a functional Streamlit dashboard and reproducible final documentation.

---

## 2. Dataset Description and Preprocessing

Dataset acquisition, raw auditing, duplicate removal, schema harmonization, window generation, and binary conversion were completed prior to this phase and preserved unchanged.

| Dataset | Role | Cleaned Flows | Nonempty Windows | Benign (0) | DDoS (1) | Excluded (-1) | DDoS Share (Eligible) |
|---|---|---:|---:|---:|---:|---:|---:|
| CIC-DDoS2019 | Train / Dev | 69,944,838 | 10,355 | 1,761 | 8,594 | 0 | 83.0% |
| NF-CSE-CIC-IDS2018-v3 | External Test | 19,487,055 | 72,170 | 52,083 | 1,716 | 18,371 | 3.19% |
| **Total** | — | **89,431,893** | **82,525** | **53,844** | **10,310** | **18,371** | **64,154 eligible** |

- Original raw flows: **90,543,166** (1,111,273 exact duplicates removed).
- Windowing: Fixed, non-overlapping, half-open **5,000 ms** intervals keyed by `(dataset_code, capture_code, window_id)`.
- Labeling policy: `0` = pure benign; `1` = ≥1 DDoS and 0 other-attack flows; `-1` = contains any other-attack flow (retained in HPC graph processing, excluded only from primary binary ML).
- Training capture breakdown (CIC-DDoS2019): `capture_code=0` (`01-12`): 5,055 DDoS, 427 benign; `capture_code=1` (`03-11`): 3,539 DDoS, 1,334 benign.

---

## 3. Graph Construction and Traffic Fingerprints

For each 5-second window:
- **Nodes (V):** Unique source and destination IPv4 addresses (self-loop endpoints remain nodes).
- **Directed edges (E):** Unique `(src_ip, dst_ip)` pairs with `src_ip != dst_ip`, aggregating flow count, combined packet counters (`packets_1 + packets_2`), and combined byte counters (`bytes_1 + bytes_2`).
- **Self-loops:** Excluded from graph topology, density, and weighted-degree calculations; retained in conventional flow statistics. Density is `0` when `|V| < 2`.

### Feature Selection for Cross-Dataset ML (Zero Test Leakage)
From 33 candidate engineered features (plus 3 metadata columns `dataset_code`, `capture_code`, `window_id` never used as predictors):
- **Excluded byte-derived features (7):** `mean_in_bytes`, `mean_out_bytes`, `max_in_bytes`, `max_out_bytes`, `total_bytes`, `mean_bytes`, `std_bytes` — conservatively excluded due to unverified exporter byte-counting semantics across CICFlowMeter and NFStream.
- **Excluded mathematically redundant features (2):** `mean_out_degree` and `mean_out_packets` — verified identical to `mean_in_degree` and `mean_in_packets` (`max |diff| = 0.000e+00` across all 82,525 windows).
- **Flow-only (7):** `flow_count`, `total_packets`, `mean_packets`, `std_packets`, `mean_duration_ms`, `std_duration_ms`, `max_duration_ms`.
- **Graph-only (17):** `unique_sources`, `unique_destinations`, `node_count`, `edge_count`, `mean_in_degree`, `max_in_degree`, `max_out_degree`, `std_in_degree`, `std_out_degree`, `density`, `mean_in_packets`, `max_in_packets`, `max_out_packets`, `source_entropy`, `destination_entropy`, `source_concentration`, `destination_concentration`.
- **Combined (24):** Flow-only (7) + Graph-only (17).

---

## 4. Hybrid Parallel HPC Architecture

A single shared source file (`src/feature_extractor_parallel.cpp`) reuses all validated structs and functions verbatim from `src/feature_extractor_v2.cpp` and compiles cleanly with zero warnings into two executables:
- `feature_extractor_omp` (`g++ -O3 -std=c++17 -fopenmp -Wall -Wextra`) — Sequential and OpenMP modes.
- `feature_extractor_hybrid` (`mpicxx -O3 -std=c++17 -fopenmp -DUSE_MPI -Wall -Wextra`) — MPI and Hybrid MPI+OpenMP modes.

**Key design choices (simple & beginner-friendly):**
- **Independent windows as work units:** Each window builds its own graph with zero shared mutable state and no locks during extraction.
- **Thread-local file streams:** Each OpenMP thread opens its own `std::ifstream` on node-local `/tmp/ddos_*` staging (memory-backed tmpfs, cleaned up by job exit traps).
- **Flow-count-balanced greedy partitioning (LPT):** Windows are sorted by descending `flow_count` and assigned greedily to the least-loaded MPI rank, achieving near-exact flow balance (e.g., `8,743,104` vs `8,743,105` flows across 8 ranks on 69.9M flows!).
- **Deterministic output ordering:** Compact trivially-copyable `WindowResult` structs (no pointers/containers) are gathered via `MPI_Gatherv`, placed at `orig_index`, and written in identical window order.
- **Thread-safe MPI:** `MPI_Init_thread(..., MPI_THREAD_FUNNELED, &provided)` verifies `provided >= 1`, and global error reduction (`MPI_Allreduce`) prevents hanging ranks.
- **Timing CSV fix:** `src/bench_helper.py` writes each metadata field in its own separate CSV column (fixing the historical quoted-prefix formatting bug in job 195658).

### Verification Against Sequential Reference
- Pilot validation job **195660** (`rdcn[27-28]`, 2 nodes): Sequential, OpenMP (`dynamic`/`guided`/`static`), MPI (`4×1`), and Hybrid (`2×2`) all passed with **0 integer mismatches, 0 float mismatches, max abs diff `0.000e+00`**.
- Full production SHA-256 verification:
  - `train_2019`: Sequential (`195658`) and 2-node Hybrid `4×12` (`195663`) are **byte-for-byte identical**: `721800ae5e999966e1cc4968eabd6361f9d7a4e0c79e595ee03b8aa085cdf6bc`.
  - `test_2018`: Sequential (`195658`) and 2-node Hybrid `4×12` (`195663`) are **byte-for-byte identical**: `e954a5f5c215ff4c4a3f89b7b53fee733222f55d0087aca4a450dc75f3f7c7ed`.

---

## 5. Experimental Setup & SLURM Jobs

| Job ID | Name | Resources | Nodes | Status | Purpose |
|---|---|---|---|---|---|
| 195658 | sequential (hist.) | 1 node, 1 CPU | historical | COMPLETED (0:0) | Verified baseline production reference |
| 195660 | `ddos_pilot_par` | 2 nodes, 4 CPUs | `rdcn[27-28]` | COMPLETED (0:0), 3s | Pilot OpenMP, MPI, Hybrid validation |
| 195661 | `ddos_pt_check` | 1 GPU node | `rdgpu01` | COMPLETED (0:0), 7s | Verified existing PyTorch 2.2.1 CUDA env |
| 195662 | `ddos_bench_1n` | 1 node (`-n 1 -c 48`) | `rdcn20` | FAILED (1:0), 2m30s | OpenMPI slot count error (fixed in 195665) |
| 195663 | `ddos_bench_2n` | 2 nodes, **80 CPUs** | `rdcn[27-28]` | COMPLETED (0:0), 5m06s | Multi-node MPI & Hybrid scaling + final CSVs |
| 195665 | `ddos_bench_1n` | 1 node, **48 CPUs** | `rdcn20` | COMPLETED (0:0), 8m33s | Single-node Seq, OpenMP, MPI & Hybrid scaling |
| 195666 | `ddos_ml_cpu` | 1 node, 4 CPUs | `rdcn25` | COMPLETED (0:0), 11s | Final ML Parquet, LR, RF, Dummy, NPZ export |
| 195667 | `ddos_ml_gpu` | 1 node, 4 CPUs, **1 A100 GPU** | `rdgpu01` | COMPLETED (0:0), 51s | PyTorch MLP + CPU vs A100 GPU benchmark |

*Environment note:* An existing working PyTorch GPU environment was discovered at `/home/apps1/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python` (Python 3.10.13, PyTorch 2.2.1, CUDA 11.8 build, NumPy 1.26.4; the modulefile pointed to a stale `/home/apps/MLDL` path). Zero packages were installed and zero home quota was consumed.

---

## 6. HPC Performance Results

All speedups use the matching same-binary single-node sequential median baseline (`train_2019`: **8.427 s** wall / **8.323 s** compute; `test_2018`: **9.775 s** wall / **8.944 s** compute). Full 82-configuration data is in `results/hpc_benchmarks_summary.csv`.

### Key Scaling Highlights — `train_2019` (69,944,838 flows, 10,355 windows)

| Mode | Nodes | Ranks × Threads | CPUs | Median Wall (s) | Compute (s) | Comm (s) | Speedup (Wall) | Efficiency (Wall) | Speedup (Compute) | Throughput (M flows/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 1 | 1 × 1 | 1 | 8.427 | 8.323 | 0.000 | 1.00× | 1.00 | 1.00× | 8.3 |
| OpenMP (`dynamic`) | 1 | 1 × 4 | 4 | 2.318 | 2.212 | 0.000 | 3.63× | 0.91 | 3.76× | 30.2 |
| OpenMP (`dynamic`) | 1 | 1 × 8 | 8 | 1.247 | 1.140 | 0.000 | 6.76× | 0.84 | 7.30× | 56.1 |
| OpenMP (`dynamic`) | 1 | 1 × 16 | 16 | 0.732 | 0.621 | 0.000 | 11.52× | 0.72 | 13.39× | 95.6 |
| OpenMP (`dynamic`) | 1 | 1 × 48 | 48 | **0.369** | 0.251 | 0.000 | **22.81×** | 0.48 | 33.13× | **189.3** |
| MPI | 1 | 48 × 1 | 48 | 0.947 | 0.252 | 0.006 | 8.90× | 0.19 | 32.97× | 73.9 |
| Hybrid | 1 | 2 × 24 | 48 | 0.598 | 0.238 | 0.003 | 14.10× | 0.29 | 35.03× | 117.0 |
| MPI | 2 | 80 × 1 | 80 | 2.050 | 0.152 | 0.032 | 4.11× | 0.05 | 54.77× | 34.1 |
| Hybrid | 2 | 8 × 10 | 80 | 1.109 | **0.143** | 0.012 | 7.60× | 0.10 | **58.33×** | 63.1 |

### OpenMP Scheduling Impact at 16 Threads
- **`train_2019`:** `dynamic, chunk=4` = **0.732 s (11.52×)** vs `static` = `5.014 s (1.68×)` vs `guided` = `5.032 s (1.68×)`. Because windows are sorted in descending flow-count order (median 9 flows, max 165,288 flows), `static` and `guided` concentrate the heaviest windows on early threads, causing extreme tail imbalance. Dynamic scheduling eliminates this bottleneck (**6.9× faster**).
- **`test_2018`:** `dynamic` = **1.683 s (5.81×)** vs `static` = `2.319 s (4.21×)` vs `guided` = `2.324 s (4.21×)`.

### Key Scaling Highlights — `test_2018` (19,487,055 flows, 72,170 windows)
- Sequential: **9.775 s** wall (`8.944 s` compute, `~0.81 s` serial CSV write).
- OpenMP 48 threads: **1.220 s** wall (**8.01×** wall speedup; **23.64×** compute speedup; **16.0M flows/s**).
- Two-node MPI `80×1`: **0.148 s** compute (**60.26×** compute speedup!), `3.019 s` wall (dominated by `mpirun` startup and serial rank-0 CSV write of 72,170 rows / 30.3 MB).
- Two-node Hybrid `8×10`: **0.164 s** compute (**54.45×** compute speedup), `1.977 s` wall (`imbalance_ratio = 1.040`).

### Why Hybrid Beats Pure MPI at 80 CPUs
On `train_2019` at 80 CPUs across 2 nodes, Hybrid `8×10` reduces `read_index_s` (`0.001 s` vs `0.145 s`), `comm_s` (`0.012 s` vs `0.032 s`), and end-to-end wall time (`1.109 s` vs `2.050 s`) compared to pure MPI `80×1` because fewer ranks contend for concurrent file opens and MPI launcher/collective overhead.

---

## 7. Machine-Learning Detection Results & Model Selection

**Pre-declared leakage-safe selection rule:** Select the model–feature configuration with highest mean positive-class F1 on internal CIC-DDoS2019 bidirectional Leave-One-Capture-Out validation (`LOCO_train0_val1` and `LOCO_train1_val0`), breaking ties by PR-AUC (Average Precision), lower FPR, simpler feature set, and lower inference time. The external NF-CSE-CIC-IDS2018-v3 dataset was **never** used for scaling, threshold tuning, feature selection, or model selection.

### Internal Validation Ranking (CIC-DDoS2019, 2-Fold LOCO)

| Rank | Model | Feature Set | # Feat. | Mean Val F1 | Mean Val PR-AUC | Mean Precision | Mean Recall | Mean FPR |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **Random Forest** | **combined** | **24** | **0.9233** | **0.9706** | 0.9229 | 0.9242 | 0.3474 |
| 2 | Random Forest | flow_only | 7 | 0.8882 | 0.9468 | 0.8921 | 0.8885 | 0.4710 |
| 3 | Random Forest | graph_only | 17 | 0.8765 | 0.9551 | 0.9114 | 0.8442 | 0.3750 |
| 4 | PyTorch MLP | combined | 24 | 0.8514 | 0.9594 | 0.9413 | 0.7867 | 0.2626 |
| 5 | Logistic Regression | combined | 24 | 0.8341 | 0.9539 | 0.9409 | 0.7619 | 0.2608 |
| 6 | Logistic Regression | graph_only | 17 | 0.8178 | 0.9506 | 0.9330 | 0.7341 | 0.2550 |
| 7 | PyTorch MLP | graph_only | 17 | 0.8135 | 0.9508 | 0.9388 | 0.7269 | 0.2506 |
| 8 | PyTorch MLP | flow_only | 7 | 0.7036 | 0.9226 | 0.9123 | 0.5912 | 0.3342 |
| 9 | Logistic Regression | flow_only | 7 | 0.6616 | 0.9136 | 0.9312 | 0.5563 | 0.3217 |

### Untouched External Test Results (NF-CSE-CIC-IDS2018-v3, 53,799 windows, threshold=0.50)

| Model | Feature Set | Accuracy | Precision | Recall | F1 | FPR | PR-AUC (AP) | TP | FP | TN | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Majority | none | 0.0319 | 0.0319 | 1.0000 | 0.0618 | 1.0000 | 0.0319 | 1,716 | 52,083 | 0 | 0 |
| **RF (Selected)** | **combined** | 0.0999 | 0.0342 | 0.9994 | 0.0661 | 0.9298 | 0.1037 | 1,715 | 48,426 | 3,657 | 1 |
| RF | flow_only | 0.0695 | 0.0331 | 1.0000 | 0.0642 | 0.9612 | 0.5127 | 1,716 | 50,061 | 2,022 | 0 |
| RF | graph_only | 0.1193 | 0.0350 | 1.0000 | 0.0675 | 0.9097 | 0.0347 | 1,716 | 47,379 | 4,704 | 0 |
| LR | flow_only | 0.5867 | 0.0424 | 0.5542 | 0.0788 | 0.4122 | 0.4798 | 951 | 21,468 | 30,615 | 765 |
| LR | graph_only | 0.1455 | 0.0360 | 1.0000 | 0.0695 | 0.8827 | 0.0394 | 1,716 | 45,973 | 6,110 | 0 |
| LR | combined | 0.1312 | 0.0354 | 1.0000 | 0.0684 | 0.8975 | 0.0393 | 1,716 | 46,743 | 5,340 | 0 |
| **PyTorch MLP** | **flow_only** | **0.7469** | **0.0962** | 0.8258 | **0.1723** | **0.2556** | **0.5448** | 1,417 | 13,315 | 38,768 | 299 |
| PyTorch MLP | graph_only | 0.1368 | 0.0356 | 1.0000 | 0.0688 | 0.8917 | 0.0384 | 1,716 | 46,440 | 5,643 | 0 |
| PyTorch MLP | combined | 0.1269 | 0.0352 | 1.0000 | 0.0681 | 0.9018 | 0.0376 | 1,716 | 46,971 | 5,112 | 0 |

### Diagnosis of Cross-Dataset Domain Shift
Within CIC-DDoS2019, adding graph features consistently improves detection for **every** model family. On the external NF-CSE-CIC-IDS2018-v3 dataset, however, unnormalized graph features trigger massive false positives. Comparing class medians explains why directly:

| Feature | 2019 Benign | 2019 DDoS | 2018 Benign | 2018 DDoS | Benign Shift |
|---|---:|---:|---:|---:|---:|
| `flow_count` | 4.0 | 10.0 | 206.0 | 666.0 | **51.5× higher** |
| `total_packets` | 40.0 | 95.0 | 2,189.0 | 16,785.5 | **54.7× higher** |
| `node_count` | 4.0 | 4.0 | 130.0 | 146.0 | **32.5× higher** |
| `edge_count` | 3.0 | 3.0 | 116.0 | 128.0 | **38.7× higher** |
| `density` | 0.333 | 0.250 | 0.007 | 0.006 | **47.6× lower** |
| `source_entropy` | 0.845 | 0.918 | 4.454 | 4.374 | **5.3× higher** |

Benign background windows in the 2018 enterprise testbed are dramatically larger and sparser than both benign and DDoS windows in 2019, shifting raw topology features completely out-of-distribution. Meanwhile, flow-only models retain substantial ranking ability (PR-AUC **0.48–0.54**, up to **17×** above the 0.0319 random baseline). Per strict leakage-safe protocol, `Random_Forest__combined` remains the formally selected model rather than retroactively tuning on external test results.

---

## 8. GPU Acceleration Results (PyTorch MLP on NVIDIA A100 80GB PCIe)

- **Architecture:** `Linear(in, 64) → ReLU → Dropout(0.1) → Linear(64, 32) → ReLU → Linear(32, 1)` (only 3,713 parameters for 24 features).
- **Training (10,355 windows, 40 epochs, batch size 256, median of 3 reps):**
  - CPU: **1.667 s** | A100 GPU: **1.634 s** (18.69 MiB allocated, 52.0 MiB reserved; **1.02×** — network is too small to saturate an A100).
- **Inference on full 53,799 external test windows (`combined`, median of 5 reps after warm-up):**

| Batch Size | CPU Total (ms) | CPU Win/s | A100 H2D (ms) | A100 Compute (ms) | A100 D2H (ms) | A100 Total (ms) | A100 Win/s | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 256 | 21.01 | 2.56M | 11.58 | 29.99 | 5.29 | 48.11 | 1.12M | CPU 2.29× faster |
| 1,024 | 8.24 | 6.53M | 4.97 | 8.72 | 1.46 | 15.50 | 3.47M | CPU 1.88× faster |
| 4,096 | 2.98 | 18.08M | 2.66 | 2.61 | 0.45 | 5.84 | 9.21M | CPU 1.96× faster |
| **53,799** | **2.59** | **20.76M** | 1.09 | **0.38** | 0.08 | **1.58** | **34.12M** | **GPU 1.64× faster (6.68× compute)** |

This demonstrates a genuine, non-fabricated GPU crossover point on the real dataset without artificial dataset inflation.

---

## 9. Dashboard, Limitations, and Future Scope

- **Streamlit Dashboard (`app.py`):** Verified across all 5 pages (`Project Overview`, `Dataset & Graph Characteristics`, `ML Detection & Selected Model`, `Window Inspector`, `HPC & GPU Benchmarks`) using `streamlit.testing.v1.AppTest` with zero exceptions. Reconstructs two small verified communication graphs directly from `data/pilot/flows.bin`.
- **Key Limitations:**
  1. Offline/replay-based analysis only — not real-time packet capture or automatic mitigation.
  2. Severe cross-dataset topology and class-prior shift degrades unnormalized graph classifiers on NF-CSE-CIC-IDS2018-v3.
  3. Serial rank-0 CSV writing (~0.84 s for 72,170 rows) and `mpirun` launch latency dominate end-to-end wall time at 48–80 CPUs.
  4. `MaxRSS` for multi-rank MPI runs is unavailable via single-process `ru_maxrss`; tmpfs staging consumes node RAM separately from process RSS.
  5. Small tabular MLP (3,713 parameters) only achieves GPU speedup at very large inference batch sizes.
  6. 18,371 other-attack windows in NF-CSE-CIC-IDS2018-v3 are excluded from primary binary ML evaluation.
- **Future Scope:**
  - Network-scale-invariant / normalized graph features (e.g., degree ratios, normalized entropy `H / log2(|V|)`).
  - Parallel binary/Parquet output writing to remove the rank-0 CSV bottleneck.
  - Multi-class attack classification incorporating the 18,371 other-attack windows.
  - Domain adaptation and per-network baseline calibration prior to deployment.

---

## 10. Concise Viva Preparation Guide

1. **Why graphs?** DDoS attacks alter collective IP-to-IP communication structure (fan-in, concentration, entropy, edge counts) that individual isolated flow records cannot see.
2. **Why five-second windows?** Fixed non-overlapping 5 s half-open intervals turn continuous flows into independent, parallelizable graph snapshots with deterministic boundaries and no flow splitting.
3. **Why sequential baseline first?** It guarantees mathematical correctness (`0` mismatches) and provides an apples-to-apples reference denominator for speedup and efficiency.
4. **Why OpenMP?** Low-overhead shared-memory parallelism across all 48 cores on one node; achieved **22.81×** end-to-end speedup with `dynamic` scheduling.
5. **Why MPI?** Distributed-memory parallelism across multiple compute nodes via InfiniBand/UCX using flow-count-balanced greedy partitioning.
6. **Why Hybrid MPI+OpenMP?** Combines multi-node reach with fewer MPI ranks, drastically lowering `read_index_s` and collective overhead vs pure MPI at 80 CPUs.
7. **Why GPU?** Accelerates batched MLP matrix operations; real crossover occurs at full-batch inference (53,799 windows), reaching **6.68× compute** and **1.64× end-to-end speedup** on the A100.
8. **Why LR, RF, and MLP?** They span linear, tree-ensemble, and neural paradigms while staying fast, interpretable, and reproducible.
9. **Why cross-dataset testing?** In-dataset splits overestimate generalization; untouched testing on a different testbed honestly exposes topology shift and class-imbalance challenges.
10. **What are speedup and parallel efficiency?** `Speedup = T_seq / T_parallel`; `Efficiency = Speedup / Total_CPUs`.
11. **Why was `Random_Forest__combined` selected despite low external F1?** Strict leakage-safe protocol requires selecting on internal CIC-DDoS2019 validation only (`F1=0.9233`, `AP=0.9706`) without peeking at external test scores.
12. **What is the biggest lesson from OpenMP scheduling?** Because window sizes span 9 to 165,288 flows, `static`/`guided` stall on Thread 0, while `dynamic, chunk=4` runs **6.9× faster** at 16 threads.

---

## 11. Reproducibility & Supplied References

- Exact launch commands and SLURM batch scripts are documented in `README.md`.
- Literature references are retained from the supplied project synopsis (`PROJECT_SYNOPSIS_DDOS_FINAL (1).docx`, References [1]–[12], including Sharafaldin et al., 2019 CIC-DDoS2019, and graph-based DDoS survey references) without adding unverified citations.
