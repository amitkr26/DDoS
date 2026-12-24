# Phase 17.2 Correction & Provenance Record

This note records exact experimental provenance, source-code vs documentation separation, and corrections applied after the seven independent audits and Phase 17.1 source repairs.

## 1. Historical vs Corrected Provenance

- **Historical experiment baseline (`eee24c2`):** All raw/consolidated HPC benchmark CSVs (`results/hpc_benchmarks_all_reps.csv`, `results/hpc_benchmarks_summary.csv`), ML validation/test CSVs (`results/ml/*.csv`), saved probabilities (`results/ml/dashboard_test_predictions.parquet`), saved `.joblib`/`.pt` checkpoints, and original plots were generated on PARAM Rudra using the pre-correction C++ and Python implementation (`195658`–`195667`).
- **Immutability verification:** All **31** historical result files under `results/` retained identical SHA-256 digests before and after Phase 17.1 and Phase 17.2.
- **Phase 17.1 source updates (untested on cluster):**
  - `src/feature_extractor_parallel.cpp`: `std::atomic<bool>` thread-safe OpenMP error propagation, uniform worksharing loop encounter, catch-all exception safety, strict integer/option/rank-conflict CLI checks, and `MPI_Allreduce` clean error exit.
  - `app.py` and `src/verify_dashboard.py`: single-row Window Inspector crash fix, full `53,799`-window inspection (`df.head(200)` removal), dual Streamlit `1.32.0`/`1.68.0` width helper, `plt.close` cleanup, dynamic overview counts, scientific context disclosures, and `20/20` passing automated `AppTest` suite on Streamlit `1.68.0`.
  - No new C++ benchmark measurements have been run on `src/feature_extractor_parallel.cpp` after Phase 17.1; cluster compilation and regression execution remain pending Phase 17.3.

## 2. Summary of Authoritative Corrections Applied in Phase 17.2

1. **OpenMP 16T schedule timings (`train_2019`):** Replaced incorrect `5.014 s` (`static`) and `5.032 s` (`guided`) with verified job `195665` values `5.017180 s` (`static`) and `5.020031 s` (`guided`) alongside `0.731649 s` (`dynamic`, median of `3` reps), disclosing `n_reps = 1` on static/guided and LPT-sorted descending window ordering (`6.86×` difference vs `static`).
2. **Dummy Majority internal context:** Incorporated `Dummy_Majority` internal LOCO results (`LOCO_train0_val1 = 0.841417`, `LOCO_train1_val0 = 0.959476`, mean `F1 = 0.900447`, mean `AP = 0.824178`) from `results/ml/ml_internal_validation_all.csv`, showing that only `Random_Forest__combined` (`0.9233`) beats the dummy classifier internally.
3. **Average Precision terminology & serialization note:** Standardized on **Average Precision (AP)** (`sklearn.metrics.average_precision_score`), distinguished stepwise AP from trapezoidal PR-AUC (`0.103695` float64 vs `0.103524` trapezoidal on `Random_Forest__combined`), disclosed the non-strict chronological order of batch inference vs `selected_model_meta.json`, and explained the `0.103695` (`float64`) vs `0.103701` (`float32`) serialization delta (`0` class prediction mismatches).
4. **Domain-shift causal framing & operational verdict:** Framed `4 -> 130` benign median nodes, `3 -> 116` edges, `4 -> 206` flows, `0.333 -> 0.007` density, `0.845 -> 4.454` source entropy, and `83.0% -> 3.19%` prevalence shifts as **plausible contributors** (not experimentally isolated sole causes) to `Random_Forest__combined`'s external failure (`F1 = 0.0661`, `FPR = 92.98%`, `Precision = 3.42%`, `Recall = 99.94%`, `AP = 0.1037` — explicitly not operationally suitable at threshold `0.50`).
5. **GPU & HPC interpretation:** Clarified GPU acceleration covers MLP training/inference only (not graph construction), GPU inference peak memory `0.0` rows are unmeasured placeholders, `58.33×` / `60.26×` are compute-only speedups excluding staging and serial I/O, MPI multi-rank `MaxRSS` is unavailable, and single-node OpenMP `48T` achieved the fastest wall time on both datasets.
6. **Dashboard verification accuracy:** Replaced the false `"zero exceptions"` claim with the audited progression (`21/22` initial audit catching the single-row `False Negatives` crash → Phase 17.1 fix → `20/20` updated regression checks on Streamlit `1.68.0`, with `1.32.0` simulated and browser inspection pending).
7. **Literature & DOCX synchronization:** Added verified Academic Related Work & References (`[1]`–`[8]`), embedded all 7 plots in `FINAL_RESEARCH_REPORT.md`, stripped leaked Markdown backticks/asterisks from `FINAL_RESEARCH_REPORT.docx`, added DOCX pagination/typography, and updated `README.md` (`D:\HPC` root).

## 3. Corrected Plot Derivative Provenance

- **File created:** `results/plots/ml_detection_comparison_corrected.png`
- **Preserved original:** `results/plots/ml_detection_comparison.png` (unchanged SHA-256)
- **Authoritative CSV inputs read without modification:**
  - `results/ml/ml_internal_validation_all.csv` (`Dummy_Majority` 2-fold F1 and AP means: `0.900447` and `0.824178`)
  - `results/ml/ml_selection_ranking.csv` (internal LOCO 9-model mean F1 and mean AP)
  - `results/ml/ml_external_test_all.csv` (untouched 2018 external F1, AP, and `Dummy_Majority` external `0.061821` F1 / `0.031897` AP)
- **Modifications over original figure:** Replaced `"PR-AUC"` axis/subplot titles with stepwise `"Average Precision (AP, sklearn average_precision_score)"`, added dashed horizontal reference lines for internal and external `Dummy_Majority` baselines, and clarified the 2019-to-2018 collapse in the figure title without altering any numerical metric.
