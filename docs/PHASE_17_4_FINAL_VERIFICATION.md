# Phase 17.4 — Final Integration, Runtime Verification & Reproducibility Audit

This document records the final Phase 17.4 verification executed across the local repository (`D:\HPC`) and an isolated verification workspace on PARAM Rudra (`/home/amitkumar/DDoS/phase17_4_verification`), closing the remaining runtime and remote checkpoint checks without modifying historical experimental results (`eee24c2`) or retraining any models.

---

## 1. Evidence Archive Provenance & Verification Scripts

- **Source archive (preserved locally outside Git):** `phase17_4_evidence.tar.gz` (`5,898` bytes, SHA-256 `d3e2508fefef861f478048ae29c5e246980d0dbbbe0d444e02f60f2f11a7b5d0`), verified byte-for-byte with zero unsafe paths, absolute paths, symlinks, or traversal entries before extraction.
- **Extracted authoritative evidence:** [`docs/evidence/phase17_4/`](./evidence/phase17_4/) (`11` extracted files, verified against [`SHA256SUMS.txt`](./evidence/phase17_4/SHA256SUMS.txt)).
- **Preserved Phase 17.4 verification harness:**
  - [`src/verification_phase17_4/run_phase17_4.slurm`](../src/verification_phase17_4/run_phase17_4.slurm) (`1,035` bytes, SHA-256 `513eb3d96f1a189781ae34ffede3cb8ad978b1bdf94864372fb33944a93ead37`)
  - [`src/verification_phase17_4/phase17_4_verify.py`](../src/verification_phase17_4/phase17_4_verify.py) (`14,952` bytes, SHA-256 `4e7b5fe8b4654b447d320085e6c3c35a77c7447710355e8cdc59468e4d684c1c`)

---

## 2. SLURM Execution & Runtime Environment Evidence

| Field | Verified Evidence (`logs/p17_4_195738.out`, `artifacts/phase17_4_summary.json`) |
|---|---|
| SLURM Job ID / Name | `195738` (`ddos_p17_4_ver`, [`verification_job_id.txt`](./evidence/phase17_4/verification_job_id.txt)) |
| Cluster / Compute Node | `paramrudra` / `rdcn20` (`Intel(R) Xeon(R) Gold 6240R CPU @ 2.40GHz`) |
| Partition / Account / QoS | `cpu` / `cdacd` / `chuk_delhi` |
| Allocated Resources | `1` node, `4` CPU cores, `8G` requested RAM, `0` GPUs |
| State / Exit Code / Elapsed | `COMPLETED` / `0:0` / `11 s` |
| Remaining Active Jobs | None |
| Outer SLURM Stderr | Empty (`0` bytes, [`logs/p17_4_195738.err`](./evidence/phase17_4/logs/p17_4_195738.err)) |
| Cluster Python & Packages | `/home/apps/anaconda3/bin/python` (`Python 3.12.4`), `streamlit 1.32.0`, `pandas 2.2.2`, `pyarrow 14.0.2`, `numpy 1.26.4`, `scikit-learn 1.4.2`, `joblib 1.4.2`, `matplotlib 3.8.4` |
| Local Python & Packages | `Python 3.13.7`, `streamlit 1.68.0`, `pandas 2.3.2`, `pyarrow 26.0.1`, `numpy 2.3.2`, `scikit-learn 1.7.2`, `joblib 1.5.2`, `torch 2.14.1` |

*Accounting note:* Any SLURM accounting default of `MaxRSS=0` is not interpreted as zero runtime memory consumption.

---

## 3. Task A — Dashboard Runtime Compatibility (`app.py`)

Both local **Streamlit 1.68.0** and live cluster **Streamlit 1.32.0** executed the corrected [`app.py`](../app.py) (`a4d782943d1b08388e5cae0e0a7bc93f67d69df1d29111b378f01d4ea3464c7c`) via [`src/verify_dashboard.py`](../src/verify_dashboard.py) (`14816e53bd8cc5c442be08135fdf2438398f55ad061a0f3ab80816f0f59881ed`) against real read-only `results/` artifacts (`results -> /home/amitkumar/DDoS/results`):

- **Pass rate:** **`20/20` automated `AppTest` checks passed** (`returncode = 0`, `STREAMLIT_APPTEST_ALL_PAGES_PASSED`) on **both** `Streamlit 1.68.0` and cluster `Streamlit 1.32.0` (`streamlit_version == "1.32.0"` confirmed at runtime).
- **Verified behaviors:** Zero obsolete width-parameter warnings (`captured=0`), all `5` dashboard pages rendered without exceptions, missing-file fallback passed, empty-result handling passed, single-row `False Negatives` selection passed without slider errors, and first/last eligible windows (`0` and `53798`, `window_id=304004213`) loaded cleanly.
- **Warning disclosure (`artifacts/streamlit_132_verify.log`):** While outer SLURM stderr ([`logs/p17_4_195738.err`](./evidence/phase17_4/logs/p17_4_195738.err)) is empty (`0` bytes), the captured `AppTest` subprocess stderr in [`streamlit_132_verify.log`](./evidence/phase17_4/artifacts/streamlit_132_verify.log) contains **`16` instances** of `RuntimeWarning: coroutine 'expire_cache' was never awaited` emitted inside Streamlit `1.32.0`'s internal cache utility (`streamlit/util.py:227`) during headless `AppTest` teardown (excluding Python's companion `Enable tracemalloc` diagnostic hint lines, which are not separate warning events). These internal teardown warnings caused zero test failures; however, cluster `AppTest` execution is explicitly documented as having non-empty internal runtime warnings rather than warning-free stderr.

---

## 4. Task B — Remaining Remote Random Forest Checkpoints

Both unselected remote checkpoints under `/home/amitkumar/DDoS/results/ml/models/` were reloaded cleanly in read-only mode without retraining, verified against [`feature_schema.json`](../results/ml/feature_schema.json), and evaluated across all `53,799` eligible external test windows (`107,598` total probability comparisons; repeated inference verification on the existing external test set, not new test data) in [`rf_remaining_verification.json`](./evidence/phase17_4/artifacts/rf_remaining_verification.json):

| Checkpoint | SHA-256 Digest | Features / Warnings | `max \|f64 - f32\|` / `f32` Round-Trip / `0.50` Mismatches | Confusion (`TP / FP / TN / FN`) | Metrics (`Acc / Prec / Rec / F1 / FPR / AP_f64`) vs CSV Max Diff |
|---|---|---|---|---|---|
| `Random_Forest__flow_only.joblib` | `109a775429090b8f80ea15e0b038ce0996cc3218682cdf77f8fc17eaf8c38571` | `7` exact match / `0` warnings | `2.980e-08` / `0.0` / `0` | `1716 / 50061 / 2022 / 0` | `0.069481 / 0.033142 / 1.000000 / 0.064158 / 0.961177 / 0.512703` (`AP` diff `2.726e-07`; others `<= 4.16e-17`) |
| `Random_Forest__graph_only.joblib` | `57f073632e8939cdbb82f4bf7252550863181b1ebc711962351cd651aae5187d` | `17` exact match / `0` warnings | `2.980e-08` / `0.0` / `0` | `1716 / 47379 / 4704 / 0` | `0.119333 / 0.034953 / 1.000000 / 0.067544 / 0.909683 / 0.034740` (`AP` diff `6.096e-08`; others `<= 7.63e-17`) |

Together with the `7` locally verified model checkpoints (`3` LR, `3` MLP, `Random_Forest__combined.joblib`), all `9` trained ML configurations (`9 × 53,799 = 484,191` comparisons) agree with [`dashboard_test_predictions.parquet`](../results/ml/dashboard_test_predictions.parquet) (`0` class mismatches at `0.50`) and [`ml_external_test_all.csv`](../results/ml/ml_external_test_all.csv).

---

## 5. Task C — Historical Cluster Integrity & Phase 17.3 Artifact Closure

- **158-file historical manifest:** `sha256sum -c phase17_3_regression/pre_manifest.sha256` returned `0` with **`158/158` OK, `0` failed** ([`pre_manifest_158_check.txt`](./evidence/phase17_4/artifacts/pre_manifest_158_check.txt)).
- **Preserved Phase 17.3 artifacts confirmed in `artifacts/phase17_4_summary.json` and [`phase17_3_logs/`](./evidence/phase17_4/artifacts/phase17_3_logs/):**
  - `feature_extractor_parallel.cpp`: `f2c6fa75dcb2b429ee615a9adcb422c7b7c3034a208dd93bcdd190a3ed6c8cc5` (`65,734` bytes)
  - `bin/feature_extractor_omp`: `f344d7fbd5d2b3f49a51ab59bc5876e52a6ea6251c6bc6ef1588baaad2da8342` (`132,536` bytes)
  - `bin/feature_extractor_hybrid`: `be6b123e53310fbc84c44a17890596678ee5ca2e20636235b57152f96f78a1cc` (`142,464` bytes)
  - `phase17_3_suite.py`: `5a4be93a02a7ae23de6203730ec5aff7ee5124364b13b06d5d721e380887057d` (`13,348` bytes)
  - `run_phase17_3.slurm`: `e57557176fe0973bb369808197ea5acecb76d1298c665c87d8db63f78cd26964` (`1,128` bytes)
  - [`p17_3_195725.out`](./evidence/phase17_4/artifacts/phase17_3_logs/p17_3_195725.out): `19955bec7752f7d3d829e03962dacef45c6c8286a754da6ba8e1a21766440c9d` (`7,733` bytes; `PHASE_17_3_REGRESSION_ALL_PASSED`)
  - [`p17_3_195725.err`](./evidence/phase17_4/artifacts/phase17_3_logs/p17_3_195725.err), [`compile_omp.log`](./evidence/phase17_4/artifacts/phase17_3_logs/compile_omp.log), and [`compile_hybrid.log`](./evidence/phase17_4/artifacts/phase17_3_logs/compile_hybrid.log): all **`0` bytes** (`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`).

---

## 6. Manual Browser Visual Verification & Limitations

- **Verification statement:** All five pages visually confirmed to render in a local browser using user-supplied screenshots; automated functional checks passed separately.
- **Confirmed rendered elements from supplied `http://127.0.0.1:8517` screenshots:**
  1. `Project Overview` (`89,431,893` cleaned flows, `82,525` nonempty windows, `64,154` binary ML-eligible windows).
  2. `Dataset & Graph Characteristics` (`7` flow-only features, `17` graph-only features, `9` conservatively excluded features).
  3. `ML Detection & Selected Model` (internal validation ranking with `Dummy_Majority` baseline and external cross-dataset generalization failure warning).
  4. `Window Inspector` (`53,799` eligible external test windows, first window ID `303722257`, ground truth `Benign`, selected prediction `DDoS`, probability `0.6226` — a genuine model false positive rather than a UI bug).
  5. `HPC & GPU Benchmarks` (CPU scaling plots and explicit compute-only vs wall-time speedup distinction).
- **Browser inspection limitations:**
  - Screenshots do not establish complete visual inspection of every lower-page section.
  - Some screenshots crop the sidebar.
  - Browser DevTools console error verification was not completed, and automated Chrome DevTools MCP inspection was blocked (`DevToolsActivePort` missing).
  - Screenshots were reviewed interactively during the session and are not archived in the repository.

---

## 7. Remaining Scientific Limitations & Final Verdict

- **Remaining limitations:**
  1. Offline/replay traffic-analysis research prototype only (saved predictions and precomputed graph features; no live packet capture or mitigation).
  2. Severe cross-dataset operational failure at threshold `0.50` (`Random_Forest__combined`: `F1 = 0.0661`, `precision = 3.42%`, `recall = 99.94%`, `FPR = 92.98%`, `AP = 0.1037` on `NF-CSE-CIC-IDS2018-v3` with `3.19%` DDoS prevalence vs `83.0%` training prevalence).
  3. Multi-node regression (`> 1` node) and full `89.43M`-flow re-benchmarking were not repeated on the Phase 17.1 corrected C++ implementation (`Job 195725` validated single-node `4`-CPU pilot parity and error propagation).
  4. Aggregate multi-rank `MaxRSS` on MPI/Hybrid runs and GPU inference peak memory remain unrecorded; strict chronological post-selection isolation was procedural rather than enforced across separate Python scripts.
- **Final technical readiness verdict:** **PASS WITH DOCUMENTED LIMITATIONS (Conditional Technical Closure).** All HPC software engineering repairs, PARAM Rudra pilot regression (`195725`), Streamlit `1.32.0` / `1.68.0` runtime verification (`195738`), all `9` ML checkpoint audits, historical `158`-file integrity checks, and documentation deliverables are verified and reproducible, while operational generalization failure and scope boundaries remain transparently reported.
