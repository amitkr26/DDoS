# Hybrid MPI–OpenMP–GPU Graph-Based DDoS Detection

Research and performance-evaluation deliverables for the C-DAC Advanced Certificate Course in HPC (AI) project on **PARAM Rudra** (C-DAC Delhi). This repository is an **offline/replay-based** traffic-analysis framework and dashboard suite; it is not a live packet-capture or operational mitigation system.

## Provenance and Regression Status

- **Historical experimental baseline (commit `eee24c2`):** All saved benchmark CSVs, binary-parity logs, trained ML checkpoints, predictions, and original plots in `results/` were generated on PARAM Rudra using the pre-correction C++ source. Historical result artifacts have been preserved unchanged.
- **Phase 17.1 source corrections (local, pre-cluster regression):** `src/feature_extractor_parallel.cpp` (OpenMP `std::atomic<bool>` error handling and strict CLI argument validation), `app.py` (single-row Window Inspector fix, full `53,799`-window inspection, Streamlit `1.32.0`/`1.68.0` compatibility, Matplotlib figure cleanup, and scientific context), and `src/verify_dashboard.py` (portable relative paths and 20 automated checks) were updated locally after the PARAM Rudra benchmark runs.
- **Validation status:**
  - `app.py`: verified locally on **Streamlit 1.68.0** (Python `3.13.7`) and on **PARAM Rudra Streamlit 1.32.0** (`Job 195738`, `rdcn20`, `4` CPUs, `11 s`, `0:0`, Python `3.12.4`) via `python -B src/verify_dashboard.py` (**20/20** `AppTest` checks passed on both environments with zero obsolete width warnings; cluster subprocess stderr emitted `16` Streamlit-internal `expire_cache` coroutine `RuntimeWarning`s without test failures, while outer SLURM stderr remained empty). All five pages visually confirmed to render in a local browser (`http://127.0.0.1:8517`) using user-supplied screenshots (`automated functional checks passed separately`; browser console inspection and automated DevTools MCP remained uncompleted/blocked). See [`docs/PHASE_17_4_FINAL_VERIFICATION.md`](docs/PHASE_17_4_FINAL_VERIFICATION.md).
  - `src/feature_extractor_parallel.cpp` (Phase 17.3 validated on single-node pilot): compiled cleanly on PARAM Rudra under `GCC 12.3.0` / `Open MPI 4.1.5` (`Job 195725`, `rdcn20`, `4` CPUs, `9 s`, `0:0`) in isolated workspace `/home/amitkumar/DDoS/phase17_3_regression`; passed all **28 primary regression tests** (`8` positive runs, `13` invalid CLI rejections, `5` Stage-1 malformed binary rejections, `2` Stage-2 worker-side OpenMP/Hybrid error-propagation checks) plus **2 determinism assertions**, matching `logs/pilot_features_195650.csv` byte-for-byte (`a6b781ef...`) with all `158` monitored historical files unchanged. Full-dataset re-benchmarking and multi-node regression were not repeated; historical `eee24c2` scaling results remain unchanged historical evidence. See `docs/PHASE_17_3_REGRESSION_AUDIT.md`.

## Repository Structure (`D:\HPC`)

- `app.py` — Five-page offline Streamlit dashboard displaying saved predictions, graph examples, and HPC/GPU metrics (precomputed results only; does not load `.joblib`/`.pt` models for live inference).
- `FINAL_RESEARCH_REPORT.md` / `FINAL_RESEARCH_REPORT.docx` — Complete research report with verified experimental tables, embedded plots, Related Work, limitations, viva guide, and verified references.
- `results/hpc_benchmarks_summary.csv` — Consolidated median metrics across 82 HPC configurations (sequential, OpenMP, MPI, 1-node and 2-node hybrid).
- `results/hpc_benchmarks_all_reps.csv` — All 244 raw benchmark and staging timing rows (including historical job `195658`).
- `results/pilot_graph_samples.json` — Two verified communication graphs extracted from `data/pilot/flows.bin`.
- `results/plots/` — Original 7 PNG figures (`hpc_*.png`, `ml_detection_comparison.png`, `confusion_matrix_selected.png`, `gpu_vs_cpu_mlp.png`) plus `ml_detection_comparison_corrected.png` (corrected derivative adding Dummy Majority baselines and Average Precision terminology).
- `results/ml/` — Feature schema (`feature_schema.json`), selected-model metadata (`selected_model_meta.json`), internal LOCO validation (`ml_internal_validation_all.csv`, `ml_selection_ranking.csv`), untouched external test results (`ml_external_test_all.csv`), domain-shift summary (`domain_shift_summary.csv`), CPU vs A100 GPU MLP benchmark (`mlp_gpu_benchmarks.csv`, `gpu_device_info.json`), compact Parquet tables (`dashboard_test_predictions.parquet`, `train_2019_fingerprints.parquet`), and saved checkpoints.
  - *Remote model artifact note:* All 3 Logistic Regression (`.joblib`), all 3 PyTorch MLP (`.pt`), and the selected `Random_Forest__combined.joblib` checkpoints are included locally; the two unselected Random Forest checkpoints (`Random_Forest__flow_only.joblib` and `Random_Forest__graph_only.joblib`) remain on PARAM Rudra under `/home/amitkumar/DDoS/results/ml/models/` and were independently verified on PARAM Rudra (`Job 195738`, `53,799` eligible windows each = `107,598` repeated comparisons, `0` warnings, `0` class mismatches).
- `src/` — Shared C++17 feature extractor (`feature_extractor_parallel.cpp`), sequential baseline (`feature_extractor_v2.cpp`, `run_sequential_v2.sh`), validation/parity scripts (`validate_features.py`, `validate_reader.py`, `compare_features.py`, `test_invalid_inputs.py`, `verify_dashboard.py`), preserved Phase 17.3 regression harness (`src/regression_phase17_3/`), preserved Phase 17.4 verification harness (`src/verification_phase17_4/run_phase17_4.slurm`, `phase17_4_verify.py`), ML/GPU pipelines (`prepare_ml_and_cpu.py`, `run_mlp_gpu.py`, `finalize_ml_and_plots.py`, `inspect_gpu_and_shift.py`), and SLURM scripts.
- `docs/` — Original synopsis (`PROJECT_SYNOPSIS_DDOS_FINAL (1).docx`), dataset description, prior presentation PDF, raw audit notebook (`01-ddos-raw-dataset-audit.ipynb`), compact raw-audit (`DDoS_Raw_Audit_20261223_053858.zip`) and windowed-inventory (`DDoS_Windowed_V1_20261223_101301.zip`) archives, SHA-256 manifests, `PHASE_17_2_CORRECTION_PROVENANCE.md`, `PHASE_17_3_REGRESSION_AUDIT.md`, `PHASE_17_4_FINAL_VERIFICATION.md`, and archived Phase 17.4 cluster evidence (`docs/evidence/phase17_4/`).

## Launching and Verifying the Dashboard Locally

Run commands from the repository root (`D:\HPC` on Windows, or any checked-out path):

**Minimal Python dependencies for dashboard visualization (`requirements.txt`):**
`streamlit>=1.32.0`, `pandas>=2.2.2`, `numpy>=1.26.4`, `pyarrow>=14.0.2`, `matplotlib>=3.8.4`

```powershell
# Optional one-time dependency install if not already present
python -m pip install -r requirements.txt

# Launch dashboard (from D:\HPC)
python -m streamlit run app.py

# Run portable automated dashboard verification suite (headless AppTest, 19 checks)
python -B src/verify_dashboard.py

# Run final repository integrity, evidence, and documentation audit
python -B src/verification_phase17_5/phase17_5_final_audit.py
```

### Required Runtime Files for Offline Dashboard Execution
`app.py` executes cleanly offline without raw datasets, SLURM, CUDA, or `.joblib`/`.pt` checkpoints, provided `results/` contains:
- `results/pilot_graph_samples.json`
- `results/hpc_benchmarks_summary.csv`
- `results/ml/feature_schema.json`, `results/ml/selected_model_meta.json`, `results/ml/gpu_device_info.json`
- `results/ml/ml_selection_ranking.csv`, `results/ml/ml_internal_validation_all.csv`, `results/ml/ml_external_test_all.csv`, `results/ml/domain_shift_summary.csv`, `results/ml/mlp_gpu_benchmarks.csv`
- `results/ml/dashboard_test_predictions.parquet`
- Dashboard PNG figures in `results/plots/` (`hpc_wall_time.png`, `hpc_speedup.png`, `hpc_efficiency.png`, `hpc_throughput.png`, `ml_detection_comparison_corrected.png`, `confusion_matrix_selected.png`, `gpu_vs_cpu_mlp.png`)

**On PARAM Rudra (legacy Streamlit 1.32.0):**
```bash
cd /home/amitkumar/DDoS
/home/apps/anaconda3/bin/streamlit run app.py --server.headless true
```

## Reproducing HPC and ML Experiments on PARAM Rudra

This repository does **not** store the raw network datasets or large binary/preprocessed ZIP archives (`DDoS_HPC_Binary_V1_20261223_104417.zip` [987 MB, SHA-256 in `docs/DDoS_HPC_Binary_V1_20261223_104417.zip.sha256`] and `DDoS_Preprocessed_V1_20261223_092553.zip` [722 MB, SHA-256 in `docs/DDoS_Preprocessed_V1_20261223_092553.zip.sha256`]). On PARAM Rudra, the binary package resides at `/home/amitkumar/DDoS/data/`.

```bash
cd /home/amitkumar/DDoS

# 1. Load cluster modules and compile both executables from src/feature_extractor_parallel.cpp
source /opt/ohpc/admin/lmod/lmod/init/profile
export MODULEPATH="/home/apps/modulefiles:/home/apps1/modulefiles:/home/apps_bk/modulefiles:$MODULEPATH"
module load compiler/gcc/12.3 compiler/openmpi/4.1.5
cd src
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra feature_extractor_parallel.cpp -o feature_extractor_omp
mpicxx -O3 -std=c++17 -fopenmp -DUSE_MPI -Wall -Wextra feature_extractor_parallel.cpp -o feature_extractor_hybrid
cd ..

# 2. Verify SHA-256 checksums of staged binary package before running jobs
sha256sum -c docs/DDoS_HPC_Binary_V1_20261223_104417.zip.sha256

# 3. Pilot parallel verification (OpenMP, MPI, Hybrid)
sbatch src/run_pilot_parallel.sh

# 4. Single-node 48-core & two-node 80-core production benchmarks
sbatch src/run_bench_single_node.sh
sbatch src/run_bench_multi_node.sh

# 5. CPU ML pipeline (LR + RF + Parquet + NPZ) & dependent A100 GPU PyTorch MLP
J_ML=$(sbatch --parsable src/run_ml_cpu_prep.sh logs/train_2019_hybrid_<JOBID>.csv logs/test_2018_hybrid_<JOBID>.csv hybrid_4x12_2n)
sbatch --dependency=afterok:$J_ML src/run_ml_gpu_job.sh
```
