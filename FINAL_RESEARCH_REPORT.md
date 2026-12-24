# A Scalable Hybrid MPI–OpenMP–GPU Framework for Graph-Based DDoS Detection and Network Traffic Analysis

**Program:** C-DAC Advanced Certificate Course in HPC (AI)

**Platform:** PARAM Rudra, C-DAC Delhi (Intel Xeon Gold 6240R CPU compute nodes; NVIDIA A100 80GB PCIe GPU compute node)

**Scope:** Offline/replay-based network traffic analysis and high-performance benchmarking framework (not a live packet-capture, real-time monitoring, or production mitigation system)

> **Experimental Provenance Notice:** All quantitative full-dataset HPC benchmarks (`82` configurations across `244` raw records), machine-learning metrics (`20` internal validation rows and `10` external test rows), saved predictions, and original figures in `results/` were produced prior to Phase 17.1 source corrections (baseline commit `eee24c2`) and are preserved unchanged. Following the Phase 17 audit, targeted concurrency and CLI validation repairs were applied to `src/feature_extractor_parallel.cpp` alongside dashboard fixes in `app.py` and `src/verify_dashboard.py`. Phase 17.3 validated the compiled corrected C++ executables (`feature_extractor_omp` and `feature_extractor_hybrid`) on PARAM Rudra (`Job 195725`, `rdcn20`, `4` CPUs, single-node pilot workload of `416` windows / `200,433` flows), passing all `28` primary regression checks and `2` determinism checks with byte-identical parity against historical `pilot_features_195650.csv` (`a6b781ef...`) and zero changes across `158` monitored historical files. Phase 17.4 (`Job 195738`, `rdcn20`, `4` CPUs, `11 s`, `0:0`) further confirmed live cluster **Streamlit 1.32.0** compatibility (`20/20` `AppTest` checks passed; `16` internal `expire_cache` coroutine warnings in subprocess stderr), verified both remaining remote Random Forest checkpoints (`107,598` repeated comparisons, `0` class mismatches), and re-verified all `158/158` historical cluster checksums. Multi-node regression and new full-dataset re-benchmarking have not been run on the modified C++ binary, so historical `eee24c2` full-dataset timings remain historical.

---

## Abstract

This project designs, implements, verifies, and benchmarks a hybrid Message Passing Interface (MPI)–OpenMP–Graphics Processing Unit (GPU) framework for graph-based Distributed Denial-of-Service (DDoS) detection over large-scale network flow datasets (**90,543,166 raw flows; 89,431,893 cleaned flows; 82,525 five-second temporal windows**). Rather than employing Graph Neural Networks (GNNs), each non-overlapping five-second temporal window is converted into a directed, weighted IPv4 communication graph summarized into engineered graph-level topology/volume features and conventional flow-level statistical features (`33` candidate features in C++, with `24` selected for cross-dataset machine learning [ML]). On PARAM Rudra, the shared C++17 implementation (`src/feature_extractor_parallel.cpp`) executes sequentially, under OpenMP shared-memory parallelism, under pure MPI distributed processing, and under hybrid MPI+OpenMP execution while matching the sequential reference output across both full production datasets (`0` integer mismatches, `0.000e+00` max floating-point difference on checked runs, and identical SHA-256 CSV checksums between sequential job `195658` and two-node hybrid `4×12` job `195663`).

On CIC-DDoS2019 (`69,944,838` cleaned flows), single-node `48`-thread OpenMP (`dynamic, chunk=4`) achieves the fastest overall feature-extraction wall time (`8.426811 s → 0.369494 s`, **22.81× wall speedup**, **189.3M flows/s**), while two-node hybrid MPI+OpenMP (`8 ranks × 10 threads = 80 CPUs`) reaches **58.33× compute-only speedup** (`8.322517 s → 0.142689 s` compute; **7.60× wall speedup** at `1.108515 s`). On NF-CSE-CIC-IDS2018-v3 (`19,487,055` cleaned flows), single-node `48`-thread OpenMP achieves **8.01× wall speedup** (`9.775257 s → 1.220488 s`), whereas two-node pure MPI (`80 ranks`) reaches **60.26× compute-only speedup** (`8.944298 s → 0.148436 s` compute; **3.24× wall speedup** at `3.018616 s`). Under strict bidirectional Leave-One-Capture-Out (LOCO) internal validation on CIC-DDoS2019, combining flow and graph features improves internal positive-class F1 and Average Precision (AP) relative to single-representation models across Logistic Regression (LR), Random Forest (RF), and PyTorch Multilayer Perceptron (MLP); however, an all-DDoS training-majority dummy baseline already reaches **0.9004** mean internal F1 due to the `83.0%` training attack prevalence, and **only Random Forest combined (`0.9233` F1, `0.9706` AP)** exceeds it. On untouched external NF-CSE-CIC-IDS2018-v3 testing (`53,799` eligible windows; `3.19%` DDoS), the selected RF combined model fails operationally (**F1 = `0.0661`**, **False-Positive Rate [FPR] = `92.98%`**, **Precision = `3.42%`**, **Recall = `99.94%`**, **AP = `0.1037`**), coinciding with severe measured distribution shifts (`32.5×` benign median node-count increase and `83.0% → 3.19%` prevalence shift). GPU acceleration applies strictly to batched PyTorch MLP training and inference—not graph construction—delivering negligible speedup in 40-epoch training (`1.02×`) on an NVIDIA A100 80GB PCIe GPU and crossing over CPU inference only at full-batch evaluation (`53,799` windows: **1.64× end-to-end**, **6.68× compute-only**).

---

## 1. Problem Statement and Research Objectives

Traditional flow-based DDoS detectors classify individual network flow records independently and therefore overlook collective host communication structure, such as many compromised sources converging on a single target host. Conversely, processing tens of millions of flow records, grouping them into temporal snapshots, and computing graph-level descriptors sequentially creates a major computational bottleneck.

**Research objectives:**
1. Audit and preserve verified network-flow preprocessing, capture-aware five-second windowing, compact binary serialization (`DDOSFLW1`/`DDOSWIN1`), and sequential feature-extraction baselines across all `89,431,893` cleaned flows.
2. Implement OpenMP shared-memory, MPI distributed-memory, and hybrid MPI+OpenMP C++ execution over identical validated graph and flow statistics with deterministic window-ordered CSV output.
3. Evaluate three model families—LR, RF, and PyTorch MLP—across `flow_only`, `graph_only`, and `combined` traffic fingerprints using leakage-safe internal validation (`CIC-DDoS2019`) and untouched external cross-dataset evaluation (`NF-CSE-CIC-IDS2018-v3`).
4. Benchmark comparable CPU parallel scaling (`1`–`48` cores on one node; up to `80` cores across two nodes) and controlled CPU vs NVIDIA A100 GPU execution for PyTorch MLP training and inference.
5. Deliver an offline Streamlit research dashboard and reproducible technical documentation separating validated empirical findings from negative ML generalization outcomes.

---

## 2. Related Work

Network intrusion and DDoS research relies heavily on labeled flow benchmarks. Sharafaldin et al. [1] introduced the `CIC-DDoS2019` dataset (`01-12` and `03-11` capture days) extracted with CICFlowMeter, exposing realistic volumetric and amplification attack vectors alongside flow statistics. Because models trained on a single capture testbed frequently overfit collector quirks or traffic scales, cross-dataset evaluation requires harmonized external benchmarks such as `NF-CSE-CIC-IDS2018-v3` developed within the University of Queensland NetFlow v3 framework [2], [3]. Differences between CICFlowMeter and NFStream exporters—particularly in byte-counting definitions and duration scales—necessitate strict feature schema auditing rather than assuming semantic equivalence.

Graph-based intrusion detection methods capture structural host relationships missed by per-flow vectors. Barsellotti et al. [4] and Abu Bakar et al. [5] proposed hierarchical Flow-to-Traffic Graph Neural Networks (`FTG-Net` and `FTG-Net-E`) combining flow- and traffic-level graph embeddings for DDoS classification. While GNN message passing increases training and memory overhead, engineered structural graph statistics combined with classical ensemble learning such as Random Forests [6] and neural MLPs implemented in scikit-learn [7] and PyTorch [8] allow fast parallel feature extraction on CPUs followed by optional GPU batch acceleration. Evaluating skewed positive classes accurately under severe class imbalance further favors Precision–Recall summarization via stepwise Average Precision (`average_precision_score`) rather than accuracy alone [7].

High-performance graph feature extraction leverages complementary parallel models: OpenMP [9] provides low-overhead shared-memory thread scheduling across multi-core sockets using `dynamic` work queues to absorb heavy window-size skew, while MPI [10] partitions independent temporal windows across distributed-memory compute nodes. For GPU deep learning evaluation, asynchronous CUDA kernel dispatch requires explicit host–device synchronization (`torch.cuda.synchronize`) and warm-up separation so H2D/D2H memory transfers are measured honestly alongside kernel compute time [8].

---

## 3. Dataset Description, Preprocessing, and Audit Lineage

Dataset auditing, exact duplicate removal, schema harmonization, temporal window indexing, and binary conversion were completed prior to HPC benchmarking (`docs/DDoS_Raw_Audit_20261223_053858.zip`, `docs/DDoS_Windowed_V1_20261223_101301.zip`) and preserved untouched.

| Dataset | Role | Raw Flows | Exact Duplicates Removed | Cleaned Flows | Nonempty Windows | Benign (`0`) | DDoS (`1`) | Excluded (`-1`) | Eligible DDoS Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIC-DDoS2019 | Train / Dev | 70,427,637 | 482,799 | 69,944,838 | 10,355 | 1,761 | 8,594 | 0 | 83.00% |
| NF-CSE-CIC-IDS2018-v3 | External Test | 20,115,529 | 628,474 | 19,487,055 | 72,170 | 52,083 | 1,716 | 18,371 | 3.19% |
| **Total** | — | **90,543,166** | **1,111,273** | **89,431,893** | **82,525** | **53,844** | **10,310** | **18,371** | **64,154 eligible** |

**Verified preprocessing and windowing rules:**
- **Exact duplicate policy:** Removed exact normalized record duplicates (`482,799` records in `03-11/Syn.csv`; `627,926` frequency-2 and `274×2 = 548` frequency-3 additional records totaling `628,474` in `NF-CSE-CIC-IDS2018-v3`). No arbitrary downsampling was applied.
- **Timestamp & duration harmonization:** Audited flow durations across all `18` CIC-DDoS2019 files confirmed `100.0%` microsecond resolution (`duration_unit_audit.csv`), converted to milliseconds cleanly. Flow timestamps map via floor division (`timestamp_ms // 5000`) into fixed, non-overlapping, half-open `[start, end)` `5,000 ms` intervals keyed by `(dataset_code, capture_code, window_id)`. Sixteen verified windows in CIC-DDoS2019 span multiple attack CSV files within the same capture day without losing membership; cross-capture merging is prevented.
- **Zero-duration, zero-byte & self-loop handling:** Zero-duration and zero-byte flows (e.g., `01-12/Syn.csv` with `9,999/10,000` sample zero-byte flows) are preserved in binary records. Because exporter audit `byte_measurement_audit.csv` revealed structural byte-counting differences between CICFlowMeter and NFStream, schema harmonization does **not** guarantee semantic equivalence—hence all `7` byte-derived features are excluded from cross-dataset ML.
- **Presence-based window labeling:** `0` = pure benign flows only; `1` = ≥1 DDoS flow and `0` other-attack flows; `-1` = ≥1 non-DDoS attack flow (`18,371` windows in `NF-CSE-CIC-IDS2018-v3`, processed by HPC feature extraction for completeness and excluded strictly from binary ML).
- **Capture breakdown (`CIC-DDoS2019`):** `capture_code=0` (`01-12`): `5,055` DDoS, `427` benign (`5,482` windows); `capture_code=1` (`03-11`): `3,539` DDoS, `1,334` benign (`4,873` windows).

---

## 4. Directed Weighted Graph Construction and Traffic Fingerprints

For each nonempty five-second window (excluding GNN message-passing layers):
- **Nodes (`V`):** Unique source and destination IPv4 addresses (`unique_sources`, `unique_destinations`, `node_count = |V|`). Endpoints appearing only in self-loop flows remain members of `V`.
- **Directed Edges (`E`):** Unique ordered pairs `(src_ip, dst_ip)` with `src_ip != dst_ip`. Repeated flows between the same ordered pair aggregate into one directed edge weighted by total flow count, bidirectional packet total (`packets_1 + packets_2`), and bidirectional byte total (`bytes_1 + bytes_2`).
- **Self-Loops:** `self_loop_flows` (`108,106` across `test_2018` in `DDoS_Windowed_V1`) are excluded from directed topology, density, and weighted-degree sums so isolated loopback traffic does not distort out/in-degree structure, while retaining full inclusion in conventional flow statistics (`flow_count`, `total_packets`, `mean_duration_ms`).
- **Mathematical definitions (verified in `src/feature_extractor_parallel.cpp` and `src/validate_features.py`):**
  - Population standard deviations (`std_in_degree`, `std_out_degree`, `std_packets`, `std_bytes`, `std_duration_ms`) divide squared deviations by `N` (`|V|` for degree metrics, including zero-degree nodes, or `flow_count` for flow metrics).
  - Directed graph density: $D = |E| / [|V|(|V| - 1)]$ when $|V| > 1$, else `0.0`.
  - Shannon entropy (base-2) and concentration over source/destination flow counts: $H = -\sum p_i \log_2 p_i$ and $C = \max_i p_i$.

### Cross-Dataset Feature Selection (24 of 33 Candidate Features)
C++ outputs `36` columns per window (`3` metadata keys `dataset_code`, `capture_code`, `window_id` + `33` numerical features). For cross-dataset ML (`src/prepare_ml_and_cpu.py`):
- **Excluded byte-derived features (`7`):** `mean_in_bytes`, `mean_out_bytes`, `max_in_bytes`, `max_out_bytes`, `total_bytes`, `mean_bytes`, `std_bytes` (unverified exporter equivalence).
- **Excluded mathematically redundant features (`2`):** `mean_out_degree` and `mean_out_packets` (identical to `mean_in_degree` and `mean_in_packets`, verified `max |diff| < 1e-12` across all `82,525` windows because $\sum \text{in} = \sum \text{out}$).
- **Flow-only (`7`):** `flow_count`, `total_packets`, `mean_packets`, `std_packets`, `mean_duration_ms`, `std_duration_ms`, `max_duration_ms`.
- **Graph-only (`17`):** `unique_sources`, `unique_destinations`, `node_count`, `edge_count`, `mean_in_degree`, `max_in_degree`, `max_out_degree`, `std_in_degree`, `std_out_degree`, `density`, `mean_in_packets`, `max_in_packets`, `max_out_packets`, `source_entropy`, `destination_entropy`, `source_concentration`, `destination_concentration`.
- **Combined (`24`):** Flow-only (`7`) + Graph-only (`17`).

---

## 5. Hybrid Parallel Architecture & Pre-Correction Source Provenance

A single C++17 implementation (`src/feature_extractor_parallel.cpp`) compiles cleanly into two executables:
- `feature_extractor_omp` (`g++ -O3 -std=c++17 -fopenmp`): Sequential and OpenMP shared-memory execution.
- `feature_extractor_hybrid` (`mpicxx -O3 -std=c++17 -fopenmp -DUSE_MPI`): Pure MPI and hybrid MPI+OpenMP distributed execution (`UCX rc,sm,self` on PARAM Rudra InfiniBand).

**Parallel architecture:**
1. **Thread-safe independent window processing:** Each window constructs its graph and extracts all `33` features independently with thread-private `std::ifstream` handles reading `/tmp` memory-backed binary staging (zero shared locks on graph extraction).
2. **Longest Processing Time (LPT) MPI partitioning:** `assign_windows_greedy()` sorts windows by descending `flow_count` and greedily assigns each window to the MPI rank with the smallest cumulative flow count (`8,743,104` vs `8,743,105` flows across `8` ranks on CIC-DDoS2019).
3. **Compact deterministic gather:** Trivially-copyable `WindowResult` structs are gathered onto Rank 0 via `MPI_Gatherv`, placed at `orig_index`, and written in identical sorted window order.
4. **Thread support & error collection:** `MPI_Init_thread(..., MPI_THREAD_FUNNELED, &mpi_provided)` confirms funneled threading (`>= 1`). Following Phase 17 audit review, Phase 17.1 updated `local_err` to `std::atomic<bool>` with `#pragma omp critical(err_state)` first-error preservation, uniform `#pragma omp for` encounter, and strict CLI checks; Phase 17.3 (`Job 195725`, `rdcn20`, `4` CPUs) compiled both binaries cleanly and verified `28` regression cases plus `2` determinism checks on the `416`-window pilot dataset (while multi-node and full-dataset re-benchmarking were not repeated).

---

## 6. Experimental Setup, SLURM Jobs, and Benchmark Methodology

| Job ID | Name | Resources | Nodes | Status | Role |
|---|---|---|---|---|---|
| 195658 | sequential (hist.) | `1` node, `1` CPU | historical | `COMPLETED (0:0)` | Baseline reference for parity checksums (historical `seq_hist_v2`) |
| 195660 | `ddos_pilot_par` | `2` nodes, `4` CPUs | `rdcn[27-28]` | `COMPLETED (0:0)`, 3s | Pilot (`416` windows) Seq/OpenMP/MPI/Hybrid parity check |
| 195661 | `ddos_pt_check` | `1` GPU node | `rdgpu01` | `COMPLETED (0:0)`, 7s | Verified pre-installed PyTorch `2.2.1` + CUDA `11.8` env |
| 195662 | `ddos_bench_1n` | `1` node (`-n 1 -c 48`) | `rdcn20` | `FAILED (1:0)`, 2m30s | OpenMPI slot count error — **excluded from benchmark results** |
| 195663 | `ddos_bench_2n` | `2` nodes, **80 CPUs** | `rdcn[27-28]` | `COMPLETED (0:0)`, 5m06s | Two-node MPI & Hybrid scaling + final hybrid `4×12` CSVs |
| 195665 | `ddos_bench_1n` | `1` node, **48 CPUs** | `rdcn20` | `COMPLETED (0:0)`, 8m33s | Single-node Seq baseline, OpenMP, MPI, and Hybrid scaling |
| 195666 | `ddos_ml_cpu` | `1` node, `4` CPUs | `rdcn25` | `COMPLETED (0:0)`, 11s | Parquet build, LOCO/external LR & RF, Dummy baseline, NPZ export |
| 195667 | `ddos_ml_gpu` | `1` node, `4` CPUs, `1` A100 | `rdgpu01` | `COMPLETED (0:0)`, 51s | PyTorch MLP training/eval + controlled CPU vs A100 benchmark |
| 195725 | `ddos_p17_3_reg` | `1` node, `4` CPUs | `rdcn20` | `COMPLETED (0:0)`, 9s | Phase 17.3 post-fix C++ single-node pilot regression (`28` tests + `2` determinism) |
| 195738 | `ddos_p17_4_ver` | `1` node, `4` CPUs | `rdcn20` | `COMPLETED (0:0)`, 11s | Phase 17.4 live Streamlit `1.32.0` suite, `2` remote RF checkpoints, `158`-file integrity check |

**Methodological timing & memory boundaries:**
- **Timing separation:** `median_compute_s` isolates parallel graph/feature computation (`MPI_Reduce(MPI_MAX)`); `median_wall_s` captures the complete `feature_extractor_*` subprocess runtime (`read_index_s + compute_s + comm_s + serial rank-0 write_s + process/MPI startup`), measured via `src/bench_helper.py`; ZIP extraction (`staging`) is timed in separate rows and **excluded** from feature-extraction throughput. End-to-end research workflow time (raw audit + preprocessing + ML training + evaluation) is distinct from feature-extraction subprocess wall time.
- **Matched sequential denominators:** Speedup and efficiency use the same-binary, same-node (`rdcn20`) sequential baseline from job `195665` (`8.426811 s` on `train_2019`; `9.775257 s` on `test_2018`), rather than historical `195658` (`8.845948 s` / `9.996870 s`).
- **Memory & scope caveats:** Multi-rank MPI/Hybrid `MaxRSS` is unavailable via single-process `ru_maxrss` and marked unavailable (never zero); node `/tmp` tmpfs binary staging consumes host RAM outside process RSS; flow-count LPT balance does not guarantee equal per-window runtime (`imbalance_ratio` tracks actual runtime skew `1.006–1.096`); cluster scaling covers `1` and `2` nodes only (`<= 80` CPUs).

---

## 7. HPC Performance Scaling Results (Historical `eee24c2`)

### 7.1 `CIC-DDoS2019` (`69,944,838` cleaned flows, `10,355` windows)

| Mode | Nodes | Ranks × Threads | CPUs | Median Wall (s) | Compute (s) | Comm (s) | Wall Speedup | Wall Eff. | Compute Speedup | Throughput (M flows/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 1 | 1 × 1 | 1 | 8.426811 | 8.322517 | 0.000000 | 1.00× | 1.00 | 1.00× | 8.30 |
| OpenMP (`dynamic`) | 1 | 1 × 4 | 4 | 2.318366 | 2.211723 | 0.000000 | 3.63× | 0.91 | 3.76× | 30.17 |
| OpenMP (`dynamic`) | 1 | 1 × 8 | 8 | 1.246697 | 1.139618 | 0.000000 | 6.76× | 0.84 | 7.30× | 56.10 |
| OpenMP (`dynamic`) | 1 | 1 × 16 | 16 | 0.731649 | 0.621431 | 0.000000 | 11.52× | 0.72 | 13.39× | 95.60 |
| **OpenMP (`dynamic`)** | **1** | **1 × 48** | **48** | **0.369494** | 0.251203 | 0.000000 | **22.81×** | 0.48 | 33.13× | **189.30** |
| MPI (`dynamic`) | 1 | 48 × 1 | 48 | 0.947031 | 0.252441 | 0.005624 | 8.90× | 0.19 | 32.97× | 73.86 |
| Hybrid (`dynamic`) | 1 | 2 × 24 | 48 | 0.597614 | 0.237565 | 0.003042 | 14.10× | 0.29 | 35.03× | 117.04 |
| MPI (`dynamic`) | 2 | 80 × 1 | 80 | 2.050343 | 0.151961 | 0.032114 | 4.11× | 0.05 | 54.77× | 34.11 |
| Hybrid (`dynamic`) | 2 | 8 × 10 | 80 | 1.108515 | **0.142689** | 0.012425 | 7.60× | 0.10 | **58.33×** | 63.10 |

### 7.2 `NF-CSE-CIC-IDS2018-v3` (`19,487,055` cleaned flows, `72,170` windows)
- **Sequential (`1` CPU):** `9.775257 s` wall (`8.944298 s` compute, `0.811690 s` serial CSV write).
- **Fastest wall time — Single-Node OpenMP `48` threads:** `1.220488 s` wall (**8.01× wall speedup**, **15.97M ≈ 16.0M flows/s**; `0.378304 s` compute = `23.64×`).
- **Two-Node Pure MPI `80×1`:** `0.148436 s` compute (**60.26× compute-only speedup**), `3.018616 s` wall (**3.24× wall speedup**), bounded by `mpirun` process launch, `read_index_s` (`0.452 s`), and rank-0 serial CSV write (`1.017 s` for `72,170` rows).
- **Two-Node Hybrid `8×10`:** `0.164259 s` compute (**54.45× compute speedup**), `1.976675 s` wall (`imbalance_ratio = 1.040`). Hybrid outperforms pure MPI at `80` CPUs by lowering rank-count startup/index contention (`read_index_s = 0.004 s` vs `0.145 s` on `train_2019`; wall `1.109 s` vs `2.050 s`).

### 7.3 OpenMP Scheduling Impact at `16` Threads (`train_2019` and `test_2018`)
- **`train_2019` (Job `195665`):** `dynamic, chunk=4` = **`0.731649 s`** (`11.52×`, median of `3` reps) vs `static` = **`5.017180 s`** (`1.68×`, `n_reps = 1`) vs `guided` = **`5.020031 s`** (`1.68×`, `n_reps = 1`) — **`dynamic` is `6.86×` faster** than `static` and `guided`.
- **`test_2018`:** `dynamic, chunk=4` = **`1.683013 s`** (`5.81×`, median of `3` reps) vs `static` = **`2.319478 s`** (`4.21×`, `n_reps = 1`) vs `guided` = **`2.323943 s`** (`4.21×`, `n_reps = 1`).
- **Methodological disclosure:** The `static` and `guided` checks used `1` repetition each on windows pre-sorted in descending `flow_count` order (`median 9`, `max 165,288` flows), concentrating heaviest windows onto initial chunks. While illustrating extreme schedule sensitivity under skewed LPT-ordered inputs, these single-rep measurements are configuration-specific observations rather than universal proof that `dynamic` always outperforms `guided` or `static` under unsorted or balanced streams.

![Figure 1: End-to-end feature-extraction subprocess wall time comparison across modes](./results/plots/hpc_wall_time.png)
*Figure 1. Subprocess end-to-end feature-extraction wall time (median across repetitions, excluding dataset ZIP staging) on CIC-DDoS2019 and NF-CSE-CIC-IDS2018-v3.*

![Figure 2: Wall-time speedup scaling vs total allocated CPUs](./results/plots/hpc_speedup.png)
*Figure 2. End-to-end wall-time speedup relative to matching same-binary sequential baselines (`8.426811 s` on 2019; `9.775257 s` on 2018).*

![Figure 3: Wall-time parallel efficiency across single-node and two-node runs](./results/plots/hpc_efficiency.png)
*Figure 3. End-to-end wall-time parallel efficiency (`Speedup / Total CPUs`) showing single-node OpenMP vs MPI and two-node scaling overhead.*

![Figure 4: Peak feature-extraction flow throughput by execution mode](./results/plots/hpc_throughput.png)
*Figure 4. Peak feature-extraction throughput (`M flows/s` based on subprocess wall time, excluding staging), led by single-node OpenMP 48T (`189.3M` and `16.0M` flows/s).*

---

## 8. Machine-Learning Methodology, Internal Validation, and External Generalization Failure

### 8.1 Leakage-Safe Evaluation Protocol & Limitations
- **Splits:** `CIC-DDoS2019` (`10,355` windows) serves for development via 2-fold bidirectional LOCO (`LOCO_train0_val1` training on `01-12` and validating on `03-11`; `LOCO_train1_val0` vice versa) and final full refitting; `NF-CSE-CIC-IDS2018-v3` (`53,799` eligible windows) serves exclusively for untouched external evaluation.
- **Fit boundaries & threshold:** `StandardScaler`, class weights (`balanced` / `pos_weight`), and model weights were fit strictly inside training folds / full training set. Classification decisions use fixed threshold **`0.50`**.
- **Chronological isolation disclosure:** Although the mathematical model-selection rule (`ml_selection_ranking.csv` / `selected_model_meta.json`) depended strictly on internal LOCO metrics and never consulted `test_2018`, external predictions for all 9 configurations were computed in batch inside `prepare_ml_and_cpu.py` and `run_mlp_gpu.py` *before* `finalize_ml_and_plots.py` wrote `selected_model_meta.json`. Thus, strict chronological freezing across separated post-selection scripts was not physically enforced.
- **Metric & serialization definitions:** Reported `pr_auc_ap` and `mean_val_ap` metrics are stepwise **Average Precision (AP)** (`sklearn.metrics.average_precision_score`), not trapezoidal Precision–Recall AUC integration (`0.103695` float64 AP vs `0.103524` trapezoidal PR-AUC on `Random_Forest__combined`). While sklearn originally computed AP in `float64` (`0.103695`), exporting `dashboard_test_predictions.parquet` in `float32` yields `0.103701` upon recomputation due to score rounding/ties, with **zero class-prediction changes** across threshold `0.50`.

### 8.2 Internal Validation Ranking (`CIC-DDoS2019`, 2-Fold LOCO)

Because `83.0%` of CIC-DDoS2019 windows are DDoS, a training-majority **`Dummy_Majority`** baseline (predicting DDoS for every window) attains Fold A (`LOCO_train0_val1`) F1 = **`0.841417`** and Fold B (`LOCO_train1_val0`) F1 = **`0.959476`** (**mean internal F1 = `0.9004`**, mean AP = `0.8242`, FPR = `1.0000`). **Only `Random_Forest__combined` (`0.9233`) exceeds this dummy baseline on mean internal F1**, proving that high internal F1 alone does not establish reliable detection.

| Rank | Model | Feature Set | # Feat. | Mean Val F1 | Mean Val AP | Mean Precision | Mean Recall | Mean FPR | Beats Dummy F1 (`0.9004`)? |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **Random Forest (Selected)** | **combined** | **24** | **0.9233** | **0.9706** | 0.9229 | 0.9242 | 0.3474 | **Yes** |
| — | *Dummy Majority (Baseline)* | *none* | *0* | *0.9004* | *0.8242* | *0.8242* | *1.0000* | *1.0000* | *Baseline* |
| 2 | Random Forest | flow_only | 7 | 0.8882 | 0.9468 | 0.8921 | 0.8885 | 0.4710 | No |
| 3 | Random Forest | graph_only | 17 | 0.8765 | 0.9551 | 0.9114 | 0.8442 | 0.3750 | No |
| 4 | PyTorch MLP | combined | 24 | 0.8514 | 0.9594 | 0.9413 | 0.7867 | 0.2626 | No |
| 5 | Logistic Regression | combined | 24 | 0.8341 | 0.9539 | 0.9409 | 0.7619 | 0.2608 | No |
| 6 | Logistic Regression | graph_only | 17 | 0.8178 | 0.9506 | 0.9330 | 0.7341 | 0.2550 | No |
| 7 | PyTorch MLP | graph_only | 17 | 0.8135 | 0.9508 | 0.9388 | 0.7269 | 0.2506 | No |
| 8 | PyTorch MLP | flow_only | 7 | 0.7036 | 0.9226 | 0.9123 | 0.5912 | 0.3342 | No |
| 9 | Logistic Regression | flow_only | 7 | 0.6616 | 0.9136 | 0.9312 | 0.5563 | 0.3217 | No |

### 8.3 Untouched External Test Results (`NF-CSE-CIC-IDS2018-v3`, `53,799` Windows, Threshold `0.50`)

| Model | Feature Set | Accuracy | Precision | Recall | F1 | FPR | AP (`pr_auc_ap`) | TP | FP | TN | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Majority | none | 0.0319 | 0.0319 | 1.0000 | 0.0618 | 1.0000 | 0.0319 | 1,716 | 52,083 | 0 | 0 |
| **RF (Selected)** | **combined** | **0.0999** | **0.0342** | **0.9994** | **0.0661** | **0.9298** | **0.1037** | **1,715** | **48,426** | **3,657** | **1** |
| RF | flow_only | 0.0695 | 0.0331 | 1.0000 | 0.0642 | 0.9612 | 0.5127 | 1,716 | 50,061 | 2,022 | 0 |
| RF | graph_only | 0.1193 | 0.0350 | 1.0000 | 0.0675 | 0.9097 | 0.0347 | 1,716 | 47,379 | 4,704 | 0 |
| LR | flow_only | 0.5867 | 0.0424 | 0.5542 | 0.0788 | 0.4122 | 0.4798 | 951 | 21,468 | 30,615 | 765 |
| LR | graph_only | 0.1455 | 0.0360 | 1.0000 | 0.0695 | 0.8827 | 0.0394 | 1,716 | 45,973 | 6,110 | 0 |
| LR | combined | 0.1312 | 0.0354 | 1.0000 | 0.0684 | 0.8975 | 0.0393 | 1,716 | 46,743 | 5,340 | 0 |
| **PyTorch MLP** | **flow_only** | **0.7469** | **0.0962** | 0.8258 | **0.1723** | **0.2556** | **0.5448** | 1,417 | 13,315 | 38,768 | 299 |
| PyTorch MLP | graph_only | 0.1368 | 0.0356 | 1.0000 | 0.0688 | 0.8917 | 0.0384 | 1,716 | 46,440 | 5,643 | 0 |
| PyTorch MLP | combined | 0.1269 | 0.0352 | 1.0000 | 0.0681 | 0.9018 | 0.0376 | 1,716 | 46,971 | 5,112 | 0 |

### 8.4 External Failure Diagnosis & Measured Domain Shifts
Although `Random_Forest__combined` ranks highest internally, **it is not suitable for operational DDoS alerting under cross-dataset deployment** at threshold `0.50`, producing **`48,426` false alarms (`92.98%` FPR, `3.42%` precision, `0.0661` F1, `9.99%` accuracy)** despite `99.94%` recall. Distinguishing ranking quality from fixed-threshold classification shows that `flow_only` models retain moderate score-ranking separation (`AP = 0.4798–0.5448` vs `0.0319` random baseline) even though their `0.50` threshold remains miscalibrated (`F1 = 0.0642–0.1723`), whereas raw unnormalized graph features collapse across all model families (`AP = 0.0347–0.1037`).

Measured class-median shifts between benign 2019 training windows and benign 2018 external windows identify **plausible primary contributors** (though not experimentally isolated causal proofs):

| Feature | 2019 Benign Med. | 2019 DDoS Med. | 2018 Benign Med. | 2018 DDoS Med. | Measured Benign Shift |
|---|---:|---:|---:|---:|---|
| `node_count` | 4.0 | 4.0 | 130.0 | 146.0 | **32.5× higher** |
| `edge_count` | 3.0 | 3.0 | 116.0 | 128.0 | **38.7× higher** |
| `flow_count` | 4.0 | 10.0 | 206.0 | 666.0 | **51.5× higher** |
| `density` | 0.333 | 0.250 | 0.007 | 0.006 | **47.6× lower** |
| `source_entropy` | 0.845 | 0.918 | 4.454 | 4.374 | **5.3× higher** |
| `DDoS Prevalence` | — | 83.0% | — | 3.19% | **26.0× lower** |

Per strict leakage-safe protocol, the external evaluation does not retroactively change the selected model (`Random_Forest__combined`).

![Figure 5: Internal validation vs external test performance with Dummy Majority baselines](./results/plots/ml_detection_comparison_corrected.png)
*Figure 5. Positive-class F1 and stepwise Average Precision (`average_precision_score`) across all 9 model–feature configurations compared against Dummy Majority internal (`0.9004` F1, `0.8242` AP) and external (`0.0618` F1, `0.0319` AP) baselines (derived from saved ML CSVs without retraining).*

![Figure 6: External test confusion matrix for Random Forest combined](./results/plots/confusion_matrix_selected.png)
*Figure 6. Untouched NF-CSE-CIC-IDS2018-v3 confusion matrix (`53,799` eligible windows) for selected `Random_Forest__combined` at threshold `0.50` (`TP=1,715`, `FP=48,426`, `TN=3,657`, `FN=1`).*

---

## 9. GPU Acceleration Evaluation (PyTorch MLP on NVIDIA A100 80GB PCIe)

- **Controlled setup (`run_mlp_gpu.py`, Job `195667`):** `PyTorch 2.2.1` (`CUDA 11.8`), NVIDIA A100 80GB PCIe vs `4` CPU threads (`OMP_NUM_THREADS=4`) on identical architecture (`Linear(in,64)-ReLU-Dropout(0.1)-Linear(64,32)-ReLU-Linear(32,1)`, **`3,713` parameters** for `combined`) with explicit `torch.cuda.synchronize()` and warm-up passes. GPU acceleration applies strictly to PyTorch MLP tensor training and inference—not graph construction.
- **Training (`10,355` samples, `40` epochs, `batch_size = 256`, median of `3` reps):** CPU = **`1.666605 s`** vs A100 GPU = **`1.634125 s`** (**`1.02×` speedup**; `18.687 MiB` allocated, `52.0 MiB` reserved). GPU training acceleration is negligible because a `3,713`-parameter MLP saturates neither SM compute nor PCIe amortization on `10,355` rows.
- **Inference (`53,799` external test windows, `combined`, median of `5` reps):**

| Batch Size | CPU Total (ms) | CPU Win/s | A100 H2D (ms) | A100 Compute (ms) | A100 D2H (ms) | A100 Total (ms) | A100 Win/s | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 256 | 21.01 | 2.56M | 11.58 | 29.99 | 5.29 | 48.11 | 1.12M | CPU 2.29× faster |
| 1,024 | 8.24 | 6.53M | 4.97 | 8.72 | 1.46 | 15.50 | 3.47M | CPU 1.88× faster |
| 4,096 | 2.98 | 18.08M | 2.66 | 2.61 | 0.45 | 5.84 | 9.21M | CPU 1.96× faster |
| **53,799** | **2.591** | **20.76M** | 1.093 | **0.381** | 0.081 | **1.577** | **34.12M** | **GPU 1.64× end-to-end (6.68× compute)** |

Small-batch GPU inference (`256`, `1,024`, `4,096`) is slower than CPU due to host-to-device (`H2D`) transfer and kernel-launch overhead, crossing over only at full batch (`53,799` windows). Peak CUDA memory was measured only during training (`reset_peak_memory_stats`); `0.0` entries in inference rows of `mlp_gpu_benchmarks.csv` are unmeasured placeholders rather than zero memory consumption.

![Figure 7: PyTorch MLP training and batched inference comparison on CPU vs NVIDIA A100](./results/plots/gpu_vs_cpu_mlp.png)
*Figure 7. Controlled CPU (`4` threads) vs NVIDIA A100 80GB PCIe benchmark for PyTorch MLP training (`1.02×`) and full-dataset inference (`1.64×` end-to-end at batch `53,799`).*

---

## 10. Verification Scope, Dashboard Audit, and Limitations

### 10.1 Independent Validation & Reproducibility Boundaries
- **Pilot mathematical verification (`src/validate_features.py`):** Independent Python reference recomputation verified all **`416` pilot windows** (`200,433` flows), executing **`13,728` feature checks** (`416 × 33`) and **`3,744` graph-summary checks** (`416 × 9`) with `<= 1.07e-13` float tolerance (`0` integer mismatches). Independent Python recomputation was **not** run over all `82,525` full-production windows, nor were individual edges validated in Python outside the pilot set.
- **Full-production C++ parity & historical determinism:** Sequential (`195658`) vs two-node Hybrid `4×12` (`195663`) CSV outputs matched byte-for-byte on both datasets (`train_2019` SHA-256 `721800ae5e999966e1cc4968eabd6361f9d7a4e0c79e595ee03b8aa085cdf6bc`; `test_2018` `e954a5f5c215ff4c4a3f89b7b53fee733222f55d0087aca4a450dc75f3f7c7ed`). Additionally, Phase 17.3 (`Job 195725`, `rdcn20`, `4` CPUs) compiled the corrected C++ source under `GCC 12.3.0` / `Open MPI 4.1.5` and passed `8` positive pilot runs (`Seq`, `OMP dynamic/static/guided`, `MPI 4×1`, `Hybrid 2×2`, plus `2` determinism repeats — all byte-identical to `pilot_features_195650.csv`, SHA-256 `a6b781ef...`), `13` invalid CLI tests, `5` Stage-1 malformed input tests, and `2` Stage-2 worker-side OpenMP/Hybrid error-propagation tests (`0` failures, `158` monitored files unchanged). Note that pilot error-injection tests demonstrate tested failure paths rather than formal proof across all concurrency cases, and full-dataset/multi-node re-benchmarking was not repeated on the corrected binary. Full deterministic retraining reproducibility of ML training across random/hardware nondeterminism was not established.
- **Saved-model inference verification:** Current desktop verification independently reloaded all **`7` locally stored models** (`3` LR, `3` MLP, selected `Random_Forest__combined`: **`376,593` repeated comparisons, `0` mismatches**), and Phase 17.4 (`Job 195738`, `rdcn20`, `Python 3.12.4`, `scikit-learn 1.4.2`) independently reloaded the remaining **`2` remote RF checkpoints** (`Random_Forest__flow_only.joblib` [`109a7754...`] and `Random_Forest__graph_only.joblib` [`57f07363...`]) across all `53,799` eligible external test windows (`107,598` repeated comparisons, `0` load warnings, exact ordered feature-schema match, `max |float64 - float32| = 2.980e-08`, `float32` round-trip difference `0.0`, `0` class mismatches at `0.50`; `AP` within `<= 2.73e-07`, remaining metrics within `<= 7.63e-17` of `ml_external_test_all.csv`). Across all `9` trained configurations, **`484,191` repeated inference comparisons** on the existing external test set matched saved predictions with zero class mismatches (while the `2` unselected RF `.joblib` artifacts remain on PARAM Rudra).

### 10.2 Streamlit Dashboard & Verification Progression (`app.py`)
The five-page Streamlit dashboard visualizes **precomputed predictions and saved artifacts only** (offline/replay analysis, not live inference or traffic monitoring).
- **Initial independent audit (`22` checks):** Passed `21/22` checks and uncovered a critical `StreamlitInvalidMinMaxError` crash on `Window Inspector → False Negatives` (`1` matching row caused `st.slider(..., 0, 0, 0)`), alongside `df.head(200)` truncation and Streamlit `1.68.0` deprecation/removed width warnings.
- **Phase 17.1 repair & updated suite (`src/verify_dashboard.py`):** Replaced `df.head(200)` and `st.slider` with bounded per-filter `st.number_input` (`1`-row direct display, full `53,799`-window reachability up to `window_id=304004213`), version-aware `1.32.0`/`1.68.0` helpers, `plt.close()` figure cleanup, dynamic overview metrics, Dummy/AP/domain-shift/HPC disclosures. The updated `20`-check regression suite (`different inventory from the initial 22-test audit`) passed **`20/20` checks on Streamlit `1.68.0`** with **zero obsolete width warnings**.
- **Cluster & Browser Verification (Phase 17.4):** Live cluster **Streamlit 1.32.0** (`Job 195738`, `rdcn20`, `Python 3.12.4`) executed `src/verify_dashboard.py` against read-only `results/` artifacts and passed **`20/20` checks** with zero obsolete width warnings; outer SLURM stderr (`logs/p17_4_195738.err`) remained empty (`0` bytes), while the captured `AppTest` subprocess stderr emitted **`16` Streamlit-internal `expire_cache` coroutine `RuntimeWarning`s** (`streamlit/util.py:227`) without affecting test outcomes (`docs/PHASE_17_4_FINAL_VERIFICATION.md`). Separately, all five pages visually confirmed to render in a local browser (`http://127.0.0.1:8517`) using user-supplied screenshots (`89,431,893` flows, `82,525` windows, `64,154` eligible windows, external generalization failure warning, `Window Inspector` window `303722257`, `HPC & GPU Benchmarks`); automated functional checks passed separately, while browser console inspection, full lower-page/sidebar coverage, and Chrome DevTools MCP automation (`DevToolsActivePort` missing) remain uncompleted.

### 10.3 Limitations & Future Scope
**Limitations:** (1) Offline/replay framework only; (2) severe external false-positive collapse (`92.98%` FPR) under unnormalized graph scale shift; (3) serial rank-0 CSV writing (`~0.84–1.02 s`) and `mpirun` startup dominate 48–80 CPU wall time; (4) `18,371` non-DDoS attack windows excluded from binary ML; (5) unavailable MPI multi-rank `MaxRSS` and unmeasured GPU inference peak memory; (6) corrected Phase 17.1 C++ binaries passed single-node `4`-CPU pilot regression (`Job 195725`), while multi-node regression and full-dataset re-benchmarking were not repeated, strict post-selection script chronology was procedural rather than enforced across separate Python runs, and browser verification rests on user-supplied partial screenshots without DevTools console inspection.
**Future Scope:** Scale-invariant graph normalization (`H / log2(|V|)`, degree ratios), parallel binary/Parquet writers to replace serial CSV output, multi-class evaluation across all attack categories, and optional multi-node regression testing if needed.

---

## 11. Conclusion

This work delivers an experimentally audited offline HPC and ML evaluation framework rather than a production DDoS defense system. Three empirical findings emerge clearly:
1. **HPC feature extraction scales strongly on multi-core CPUs:** Shared C++17 graph construction achieved `22.81×` (`CIC-DDoS2019`, `189.3M flows/s`) and `8.01×` (`NF-CSE-CIC-IDS2018-v3`, `16.0M flows/s`) end-to-end wall-time speedup on `48` threads with dynamic scheduling, and up to `58.33×`–`60.26×` compute-only speedup across two nodes, while preserving deterministic parallel parity on historical production runs.
2. **Graph features help internally yet require dummy-baseline scrutiny:** Combining flow and graph features raised internal LOCO mean F1 over single-set models within every model family, but only `Random_Forest__combined` (`0.9233`) surpassed the trivial all-DDoS dummy baseline (`0.9004`).
3. **Cross-dataset generalization failed and GPU gains are batch-dependent:** `Random_Forest__combined` failed operationally on untouched NF-CSE-CIC-IDS2018-v3 (`F1 = 0.0661`, `FPR = 92.98%`), demonstrating honest domain-shift failure rather than concealed overfitting, while A100 GPU acceleration emerged only at large-batch MLP inference (`1.64×` end-to-end at `53,799` windows; `1.02×` training).

---

## 12. Concise Viva Preparation Guide

1. **Why graphs over flows alone?** Graphs summarize collective IP-to-IP fan-in, concentration, entropy, and edge density invisible in isolated flow rows, improving internal LOCO detection across LR, RF, and MLP.
2. **Why `5`-second `[start, end)` capture-aware windows?** Fixed half-open intervals turn multi-file flow captures into independent, deterministic graph snapshots suitable for parallel execution.
3. **Why OpenMP beat multi-node MPI/Hybrid on wall time (`0.369 s` vs `1.109 s`)?** Graph extraction compute took `<0.25 s`, so process spawning, MPI setup, and serial rank-0 CSV I/O outweighed cross-node compute gains (`0.143 s`).
4. **What did the `16`-thread scheduling experiment show?** Under descending flow-count ordering (`median 9`, `max 165,288` flows), `dynamic, chunk=4` (`0.732 s`) ran **`6.86×` faster** than single-rep `static` (`5.017 s`) and `guided` (`5.020 s`) due to head-heavy thread imbalance.
5. **Why is `Random_Forest__combined` selected despite `0.0661` external F1?** Leakage-safe protocol mandates selecting purely on internal CIC-DDoS2019 LOCO validation (`0.9233` F1 > `0.9004` dummy baseline) without tuning on the external testbed.
6. **Why does the selected model trigger `92.98%` FPR on 2018 data?** Benign enterprise windows in 2018 have `32.5×` more nodes and `51.5×` more flows than 2019 benign windows, while DDoS prevalence drops `83.0% → 3.19%` (plausible scale/prior shift contributors).
7. **Does `pr_auc_ap` mean trapezoidal PR-AUC?** No — it is stepwise Average Precision (`average_precision_score`), which equals `0.103695` (`float64`) / `0.103701` (`float32`) vs `0.103524` trapezoidal PR-AUC on `Random_Forest__combined`.
8. **Does GPU accelerate graph construction?** No — all graph construction runs on CPU in C++ (OpenMP/MPI); the A100 GPU only benchmarks PyTorch MLP training (`1.02×`) and batched inference (`1.64×` end-to-end at `53,799` windows).

---

## 13. Reproducibility & Verified References

Reproduction commands and SLURM batch scripts are documented in `README.md`. References `[1]`–`[10]` below cite the verified primary dataset papers, foundational ML/HPC publications, and official API documentation cited in the text (synopsis conference citations with missing author lists were excluded rather than copied unverified; network URL resolution beyond web search summaries was not re-tested during report finalization).

1. I. Sharafaldin, A. H. Lashkari, S. Hakak, and A. A. Ghorbani, "Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy," *2019 International Carnahan Conference on Security Technology (ICCST)*, 2019, pp. 1–8. DOI: https://doi.org/10.1109/CCST.2019.8888419
2. M. Sarhan, S. Layeghy, N. Moustafa, and M. Portmann, "NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems," *Big Data Technologies and Applications (BDTA)*, arXiv:2011.09144, 2021. DOI: https://doi.org/10.48550/arXiv.2011.09144
3. M. Luay, S. Layeghy, M. Sarhan, S. Hosseininoorbin, N. Moustafa, and M. Portmann, *NF-CSE-CIC-IDS2018-v3*, The University of Queensland eSpace Dataset, 2025. DOI: https://doi.org/10.48610/ece9b83
4. L. Barsellotti, L. De Marinis, F. Cugini, and F. Paolucci, "FTG-Net: Hierarchical Flow-to-Traffic Graph Neural Network for DDoS Attack Detection," *2023 IEEE 24th International Conference on High Performance Switching and Routing (HPSR)*, 2023. DOI: https://doi.org/10.1109/HPSR57248.2023.10147929
5. R. Abu Bakar, L. De Marinis, F. Cugini, and F. Paolucci, "FTG-Net-E: A Hierarchical Ensemble Graph Neural Network for DDoS Attack Detection," *Computer Networks*, vol. 250, article 110508, 2024. DOI: https://doi.org/10.1016/j.comnet.2024.110508
6. L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. DOI: https://doi.org/10.1023/A:1010933404324
7. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011; and scikit-learn API reference for `sklearn.metrics.average_precision_score` ($\text{AP} = \sum_n (R_n - R_{n-1}) P_n$). URL: http://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf
8. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *Advances in Neural Information Processing Systems (NeurIPS)*, 2019; and PyTorch CUDA Semantics (`torch.cuda.synchronize`). URL: https://pytorch.org/docs/stable/notes/cuda.html
9. L. Dagum and R. Menon, "OpenMP: An Industry-Standard API for Shared-Memory Programming," *IEEE Computational Science & Engineering*, vol. 5, no. 1, pp. 46–55, 1998. DOI: https://doi.org/10.1109/99.660313
10. Message Passing Interface Forum, *MPI: A Message-Passing Interface Standard*, Version 4.0, 2021.
