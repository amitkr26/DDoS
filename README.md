# Hybrid MPI–OpenMP–GPU Graph-Based DDoS Detection

Compact final deliverables for the C-DAC Advanced Certificate Course in HPC (AI) research project on PARAM Rudra.

## Directory Contents
- `app.py` — Streamlit dashboard (5 pages, reads only compact saved artifacts).
- `FINAL_RESEARCH_REPORT.md` / `FINAL_RESEARCH_REPORT.docx` — Complete research report with verified tables, plots, limitations, and viva guide.
- `results/hpc_benchmarks_summary.csv` — Consolidated median metrics across 82 HPC configurations (sequential, OpenMP, MPI, hybrid 1-node & 2-node).
- `results/hpc_benchmarks_all_reps.csv` — All 244 raw timing rows (including corrected historical job `195658` format).
- `results/pilot_graph_samples.json` — Two verified communication graphs extracted directly from `data/pilot/flows.bin`.
- `results/plots/` — 7 publication-ready PNG charts.
- `results/ml/` — Feature schema, internal LOCO validation results, untouched external test results, domain-shift summary, GPU benchmark CSV, selected model metadata, compact Parquet datasets, and saved model weights (all 3 LR models, all 3 PyTorch MLP models, and the selected `Random_Forest__combined.joblib`; the other 2 unselected RF `.joblib` files remain on PARAM Rudra under `/home/amitkumar/DDoS/results/ml/models/`).
- `src/` — Shared parallel C++ processor (`feature_extractor_parallel.cpp`), validated sequential baseline (`feature_extractor_v2.cpp`, `run_sequential_v2.sh`), validation/diagnostic scripts, Python helpers, ML/GPU scripts, and SLURM batch scripts.
- `docs/` — Original project synopsis, dataset description, previous presentation PDF, raw dataset audit notebook, compact raw-audit and windowed-metadata archives, and SHA-256 checksums for all archives. *(The two large binary/preprocessed archives `DDoS_HPC_Binary_V1_*.zip` [987 MB] and `DDoS_Preprocessed_V1_*.zip` [722 MB] exceed GitHub's 100 MB per-file limit; `DDoS_HPC_Binary_V1_*.zip` is stored on PARAM Rudra at `/home/amitkumar/DDoS/data/`.)*

## Launching the Streamlit Dashboard

**On PARAM Rudra (or any machine with `streamlit`, `pandas`, `pyarrow`, `matplotlib`, `numpy`):**
```bash
cd /home/amitkumar/DDoS
/home/apps/anaconda3/bin/streamlit run app.py --server.headless true
```

**On local Windows (after installing dashboard dependencies once if missing):**
```powershell
python -m pip install streamlit pandas pyarrow matplotlib numpy
cd D:\HPC\deliverables
streamlit run app.py
```

## Reproducing Key HPC & ML Experiments on PARAM Rudra

```bash
cd /home/amitkumar/DDoS

# 1. Compile both executables from one shared source file
source /opt/ohpc/admin/lmod/lmod/init/profile
export MODULEPATH="/home/apps/modulefiles:/home/apps1/modulefiles:/home/apps_bk/modulefiles:$MODULEPATH"
module load compiler/gcc/12.3 compiler/openmpi/4.1.5
cd src
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra feature_extractor_parallel.cpp -o feature_extractor_omp
mpicxx -O3 -std=c++17 -fopenmp -DUSE_MPI -Wall -Wextra feature_extractor_parallel.cpp -o feature_extractor_hybrid
cd ..

# 2. Pilot parallel verification (OpenMP, MPI, Hybrid)
sbatch src/run_pilot_parallel.sh

# 3. Single-node 48-core & two-node 80-core production benchmarks
sbatch src/run_bench_single_node.sh
sbatch src/run_bench_multi_node.sh

# 4. ML pipeline (LR + RF + Parquet + NPZ export) & dependent A100 GPU PyTorch MLP
J_ML=$(sbatch --parsable src/run_ml_cpu_prep.sh logs/train_2019_hybrid_<JOBID>.csv logs/test_2018_hybrid_<JOBID>.csv hybrid_4x12_2n)
sbatch --dependency=afterok:$J_ML src/run_ml_gpu_job.sh
```
