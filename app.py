#!/usr/bin/env python3
"""Streamlit dashboard for the Hybrid MPI-OpenMP-GPU Graph-Based DDoS Detection project.
Loads compact saved deliverables only (offline result visualization; no live inference or HPC execution).
"""
import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="HPC Graph-Based DDoS Detection Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ML_DIR = RESULTS / "ml"
PLOTS_DIR = RESULTS / "plots"


def _st_version_tuple():
    parts = []
    for tok in getattr(st, "__version__", "0.0.0").split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _supports_string_width():
    # Streamlit >= 1.50 introduces width="stretch"/"content" and deprecates use_container_width.
    # Older releases (including 1.32.0) have a width: int | None parameter that rejects strings.
    return _st_version_tuple() >= (1, 50, 0)


def show_dataframe(container, df, **kwargs):
    params = inspect.signature(container.dataframe).parameters
    call_kwargs = dict(kwargs)
    if _supports_string_width() and "width" in params:
        call_kwargs.setdefault("width", "stretch")
    elif "use_container_width" in params:
        call_kwargs.setdefault("use_container_width", True)
    return container.dataframe(df, **call_kwargs)


def show_image(container, img_path, caption=None):
    params = inspect.signature(container.image).parameters
    if _supports_string_width() and "width" in params:
        return container.image(str(img_path), caption=caption, width="stretch")
    if "use_container_width" in params:
        return container.image(str(img_path), caption=caption, use_container_width=True)
    if "use_column_width" in params:
        return container.image(str(img_path), caption=caption, use_column_width=True)
    return container.image(str(img_path), caption=caption)


@st.cache_data
def load_json(path_str):
    p = Path(path_str)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data
def load_csv(path_str):
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_parquet(path_str):
    p = Path(path_str)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def draw_simple_graph(graph_obj, title):
    """Draw a verified small directed communication graph using matplotlib (no networkx needed)."""
    nodes = graph_obj["nodes"]
    edges = graph_obj["edges"]
    n = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {node: (np.cos(a), np.sin(a)) for node, a in zip(nodes, angles)}

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    max_f = max((e["flows"] for e in edges), default=1)
    for e in edges:
        x1, y1 = pos[e["src"]]
        x2, y2 = pos[e["dst"]]
        lw = 0.7 + 2.8 * (e["flows"] / max_f)
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#4b5563", lw=lw, shrinkA=10, shrinkB=10, alpha=0.75),
        )
    xs = [pos[nd][0] for nd in nodes]
    ys = [pos[nd][1] for nd in nodes]
    node_col = "#d62728" if graph_obj["window_label"] == 1 else "#2ca02c"
    ax.scatter(xs, ys, s=260, color=node_col, zorder=3, edgecolors="white", linewidths=1.2)
    for nd in nodes:
        x, y = pos[nd]
        ax.text(x, y, nd, ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=4)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    return fig


def _extract_flow_counts(hpc_sum):
    if hpc_sum.empty or "dataset" not in hpc_sum.columns or "flows" not in hpc_sum.columns:
        return None, None
    tr_sub = hpc_sum.loc[hpc_sum["dataset"] == "train_2019", "flows"].dropna()
    te_sub = hpc_sum.loc[hpc_sum["dataset"] == "test_2018", "flows"].dropna()
    tr_flows = int(tr_sub.iloc[0]) if not tr_sub.empty else None
    te_flows = int(te_sub.iloc[0]) if not te_sub.empty else None
    return tr_flows, te_flows


def _render_external_warning(selected_meta, domain_shift):
    if not selected_meta:
        return
    em = selected_meta.get("external_test_metrics", {})
    if not em:
        return
    shift_bits = []
    if not domain_shift.empty and "feature" in domain_shift.columns:
        ds_map = domain_shift.set_index("feature")
        if "node_count" in ds_map.index:
            shift_bits.append(
                f"benign median nodes: {int(ds_map.loc['node_count', 'tr_benign_med'])} -> "
                f"{int(ds_map.loc['node_count', 'te_benign_med'])}"
            )
        if "flow_count" in ds_map.index:
            shift_bits.append(
                f"benign median flows: {int(ds_map.loc['flow_count', 'tr_benign_med'])} -> "
                f"{int(ds_map.loc['flow_count', 'te_benign_med'])}"
            )
    shift_text = ", ".join(shift_bits) if shift_bits else "benign median nodes: 4 -> 130, benign median flows: 4 -> 206"
    st.warning(
        f"**External Generalisation Warning (`{selected_meta.get('selected_key', 'Random_Forest__combined')}`):** "
        f"On untouched NF-CSE-CIC-IDS2018-v3 (`53,799` eligible windows at threshold `{selected_meta.get('threshold', 0.5)}`), "
        f"F1 = **{em.get('f1', 0.0):.4f}**, FPR = **{em.get('fpr', 0.0) * 100:.2f}%**, "
        f"Precision = **{em.get('precision', 0.0) * 100:.2f}%**, Recall = **{em.get('recall', 0.0) * 100:.2f}%**, "
        f"Average Precision (AP) = **{em.get('pr_auc_ap', 0.0):.4f}**. "
        f"**This selected model is not operationally suitable for DDoS alerting at threshold 0.50.** "
        f"Measured distribution shift ({shift_text}; DDoS window prevalence 83.0% -> 3.19%) provides plausible "
        f"contributors to this cross-dataset failure rather than proven sole causal factors."
    )


def main():
    schema = load_json(str(ML_DIR / "feature_schema.json"))
    selected_meta = load_json(str(ML_DIR / "selected_model_meta.json"))
    gpu_info = load_json(str(ML_DIR / "gpu_device_info.json"))
    pilot_graphs = load_json(str(RESULTS / "pilot_graph_samples.json"))

    val_rank = load_csv(str(ML_DIR / "ml_selection_ranking.csv"))
    val_all = load_csv(str(ML_DIR / "ml_internal_validation_all.csv"))
    ext_all = load_csv(str(ML_DIR / "ml_external_test_all.csv"))
    domain_shift = load_csv(str(ML_DIR / "domain_shift_summary.csv"))
    hpc_sum = load_csv(str(RESULTS / "hpc_benchmarks_summary.csv"))
    gpu_bench = load_csv(str(ML_DIR / "mlp_gpu_benchmarks.csv"))
    test_preds = load_parquet(str(ML_DIR / "dashboard_test_predictions.parquet"))

    st.title("Hybrid MPI–OpenMP–GPU Graph-Based DDoS Detection")
    st.caption(
        "C-DAC Advanced Certificate Course in HPC (AI) | Offline/replay-based network traffic analysis "
        "on PARAM Rudra using saved precomputed results (CIC-DDoS2019 training → NF-CSE-CIC-IDS2018-v3 external testing; not live or real-time detection)"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Project Overview",
            "Dataset & Graph Characteristics",
            "ML Detection & Selected Model",
            "Window Inspector",
            "HPC & GPU Benchmarks",
        ],
    )

    if page == "Project Overview":
        tr_flows, te_flows = _extract_flow_counts(hpc_sum)
        total_flows = (tr_flows + te_flows) if (tr_flows is not None and te_flows is not None) else None

        tr_win = schema.get("train_windows")
        te_win = schema.get("test_total_windows")
        te_elig = schema.get("test_eligible_windows")
        total_win = (tr_win + te_win) if (tr_win is not None and te_win is not None) else None
        binary_ml_win = (tr_win + te_elig) if (tr_win is not None and te_elig is not None) else None

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Cleaned Flows", f"{total_flows:,}" if total_flows is not None else "Unavailable")
        col2.metric("Nonempty 5s Windows", f"{total_win:,}" if total_win is not None else "Unavailable")
        col3.metric("Binary ML Windows", f"{binary_ml_win:,}" if binary_ml_win is not None else "Unavailable")
        col4.metric("Selected Model", selected_meta.get("selected_model", "Unavailable").replace("_", " "))

        st.markdown("### Approved Pipeline")
        st.markdown(
            "Raw datasets → Audit & preprocessing → 5-second non-overlapping windows → "
            "Directed weighted communication graphs → Flow & graph feature extraction (33 candidate features; 24 used in primary ML) → "
            "Leakage-safe offline ML evaluation (LR, RF, PyTorch MLP) → HPC scaling (Sequential, OpenMP, MPI, Hybrid, A100 GPU) → "
            "Streamlit Dashboard (saved predictions & benchmark artifacts)"
        )

        st.markdown("### Verified Dataset Summary")
        if schema:
            tr_ben = int(schema.get("train_benign", 0))
            tr_ddos = int(schema.get("train_ddos", 0))
            tr_share = f"{(100.0 * tr_ddos / tr_win):.1f}%" if tr_win else "N/A"
            te_ben = int(schema.get("test_benign", 0))
            te_ddos = int(schema.get("test_ddos", 0))
            te_excl = int(schema.get("test_excluded_other_attack", 0))
            te_share = f"{(100.0 * te_ddos / te_elig):.2f}%" if te_elig else "N/A"

            ds_table = pd.DataFrame([
                {
                    "Dataset": "CIC-DDoS2019 (Train / Dev)",
                    "Cleaned Flows": f"{tr_flows:,}" if tr_flows is not None else "Unavailable",
                    "Nonempty Windows": tr_win,
                    "ML-Eligible Windows": tr_win,
                    "Benign (0)": tr_ben,
                    "DDoS (1)": tr_ddos,
                    "Excluded (-1)": 0,
                    "DDoS Share (Eligible)": tr_share,
                },
                {
                    "Dataset": "NF-CSE-CIC-IDS2018-v3 (External Test)",
                    "Cleaned Flows": f"{te_flows:,}" if te_flows is not None else "Unavailable",
                    "Nonempty Windows": te_win,
                    "ML-Eligible Windows": te_elig,
                    "Benign (0)": te_ben,
                    "DDoS (1)": te_ddos,
                    "Excluded (-1)": te_excl,
                    "DDoS Share (Eligible)": te_share,
                },
            ])
            show_dataframe(st, ds_table, hide_index=True)
        else:
            st.warning("Dataset schema artifact (results/ml/feature_schema.json) is not available.")

        if selected_meta:
            st.markdown("### Selected Final Model (Chosen via Internal Validation Only)")
            iv = selected_meta["internal_val_summary"]
            em = selected_meta["external_test_metrics"]
            st.info(
                f"**{selected_meta['selected_key']}** | Feature set: `{selected_meta['selected_feature_set']}` "
                f"({em['n_features']} features) | Threshold: `{selected_meta['threshold']}`\n\n"
                f"- Internal val (2019 LOCO) mean F1: **{iv['mean_f1']:.4f}**, Average Precision (AP): **{iv['mean_pr_auc_ap']:.4f}**, FPR: **{iv['mean_fpr']:.4f}**\n"
                f"- Untouched external test (2018) F1: **{em['f1']:.4f}**, Average Precision (AP): **{em['pr_auc_ap']:.4f}**, "
                f"Precision: **{em['precision']:.4f}**, Recall: **{em['recall']:.4f}**, FPR: **{em['fpr']:.4f}**"
            )
            _render_external_warning(selected_meta, domain_shift)
            st.caption(selected_meta["selection_rule"])

    elif page == "Dataset & Graph Characteristics":
        st.subheader("Feature Sets Used in Primary Cross-Dataset ML")
        if schema:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"**Flow-only ({len(schema['feature_sets']['flow_only'])})**")
                st.write(schema["feature_sets"]["flow_only"])
            with c2:
                st.markdown(f"**Graph-only ({len(schema['feature_sets']['graph_only'])})**")
                st.write(schema["feature_sets"]["graph_only"])
            with c3:
                st.markdown("**Conservatively Excluded**")
                st.write({"Byte-derived (7)": schema["excluded_byte_features"], "Redundant mean (2)": schema["excluded_redundant_features"]})
        else:
            st.warning("Feature schema artifact is not available.")

        if not test_preds.empty and schema:
            st.subheader("Feature Distribution on External Test Windows (Benign vs DDoS)")
            feat_choice = st.selectbox("Select feature to inspect", schema["feature_sets"]["combined"], index=0)
            fig, ax = plt.subplots(figsize=(8, 3.6))
            try:
                b_vals = np.log1p(test_preds.loc[test_preds["window_label"] == 0, feat_choice].to_numpy())
                d_vals = np.log1p(test_preds.loc[test_preds["window_label"] == 1, feat_choice].to_numpy())
                ax.hist(b_vals, bins=40, density=True, alpha=0.6, label=f"Benign (n={len(b_vals):,})", color="#2ca02c")
                ax.hist(d_vals, bins=40, density=True, alpha=0.6, label=f"DDoS (n={len(d_vals):,})", color="#d62728")
                ax.set_xlabel(f"log(1 + {feat_choice})")
                ax.set_ylabel("Density")
                ax.legend()
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
            finally:
                plt.close(fig)

        if not domain_shift.empty:
            st.subheader("Measured Feature Scale Shift (2019 Train vs 2018 External Test Medians)")
            show_dataframe(st, domain_shift, hide_index=True)

        if pilot_graphs:
            st.subheader("Verified Communication Graph Examples (from pilot/flows.bin)")
            st.caption("IPv4 endpoints are relabeled n1..nK; self-loop edges are excluded from graph topology per project policy.")
            cols = st.columns(len(pilot_graphs))
            for col, (name, g) in zip(cols, pilot_graphs.items()):
                with col:
                    lbl = "DDoS" if g["window_label"] == 1 else "Benign"
                    title = f"{lbl} Window (id={g['window_id']})\n{g['flow_count']} flows | {g['node_count']} nodes | {g['edge_count']} edges | density={g['density']:.3f}"
                    gfig = draw_simple_graph(g, title)
                    try:
                        st.pyplot(gfig)
                    finally:
                        plt.close(gfig)

    elif page == "ML Detection & Selected Model":
        st.subheader("Internal Validation Ranking (CIC-DDoS2019, Leave-One-Capture-Out)")
        if not val_all.empty:
            dummy_rows = val_all[val_all["model"] == "Dummy_Majority"].copy()
            if not dummy_rows.empty:
                fold_map = {str(r["fold"]): float(r["f1"]) for _, r in dummy_rows.iterrows()}
                f_a = fold_map.get("LOCO_train0_val1", float(dummy_rows["f1"].iloc[0]))
                f_b = fold_map.get("LOCO_train1_val0", float(dummy_rows["f1"].iloc[-1]))
                dummy_mean_f1 = float(dummy_rows["f1"].mean())
                rf_mean_f1 = float(selected_meta.get("internal_val_summary", {}).get("mean_f1", 0.9233))
                st.info(
                    f"**Dummy Majority Baseline Context (`Dummy_Majority`, predicts DDoS for every window):** "
                    f"Fold A (`LOCO_train0_val1`) F1 = **{f_a:.6f}**, Fold B (`LOCO_train1_val0`) F1 = **{f_b:.6f}**, "
                    f"mean internal F1 = **{dummy_mean_f1:.4f}** (`{dummy_mean_f1:.6f}`), FPR = `1.0000` (due to CIC-DDoS2019's 83.0% DDoS window share). "
                    f"Among the 9 trained configurations, **only the selected `Random_Forest__combined` (`{rf_mean_f1:.4f}`) exceeds this dummy classifier on mean internal F1**; "
                    f"high internal F1 alone does not prove reliable detection."
                )

        if not val_rank.empty:
            disp_val = val_rank.rename(columns={"mean_val_ap": "mean_val_AP (pr_auc_ap)"})
            show_dataframe(st, disp_val, hide_index=True)

        st.subheader("Untouched External Test Results (NF-CSE-CIC-IDS2018-v3, 53,799 windows)")
        _render_external_warning(selected_meta, domain_shift)
        if not ext_all.empty:
            disp_ext = ext_all.rename(columns={"pr_auc_ap": "Average Precision (AP) [pr_auc_ap]"})
            show_dataframe(st, disp_ext, hide_index=True)

        st.caption(
            "Terminology note: `Average Precision (AP)` corresponds to the saved CSV column `pr_auc_ap` computed using stepwise "
            "`average_precision_score`, not trapezoidal PR-AUC integration."
        )

        p1 = PLOTS_DIR / "ml_detection_comparison_corrected.png"
        p2 = PLOTS_DIR / "confusion_matrix_selected.png"
        c1, c2 = st.columns([1.6, 1.0])
        if p1.exists():
            show_image(
                c1,
                p1,
                caption="Internal Validation vs External Test Metrics vs Dummy_Majority Baselines (AP via sklearn.metrics.average_precision_score, not trapezoidal PR-AUC)",
            )
        if p2.exists():
            show_image(c2, p2, caption="Selected Model External Test Confusion Matrix (threshold = 0.50)")

    elif page == "Window Inspector":
        st.subheader("Inspect Any Eligible External Test Window (NF-CSE-CIC-IDS2018-v3)")
        st.caption(
            "Offline result inspector displaying precomputed saved probabilities from `dashboard_test_predictions.parquet` "
            "(not live model inference or real-time network detection)."
        )
        if test_preds.empty or not selected_meta or not schema:
            st.warning("Prediction or schema artifact not available.")
        else:
            sel_prob_col = f"prob__{selected_meta['selected_key']}"
            filt = st.selectbox(
                "Filter windows",
                ["All eligible", "True DDoS (1)", "True Benign (0)", "False Positives", "False Negatives", "True Positives"],
            )
            df = test_preds.copy()
            df["pred_selected"] = (df[sel_prob_col] >= 0.5).astype(int)
            if filt == "True DDoS (1)":
                df = df[df["window_label"] == 1]
            elif filt == "True Benign (0)":
                df = df[df["window_label"] == 0]
            elif filt == "False Positives":
                df = df[(df["window_label"] == 0) & (df["pred_selected"] == 1)]
            elif filt == "False Negatives":
                df = df[(df["window_label"] == 1) & (df["pred_selected"] == 0)]
            elif filt == "True Positives":
                df = df[(df["window_label"] == 1) & (df["pred_selected"] == 1)]

            df = df.reset_index(drop=True)
            total_matches = len(df)
            st.write(f"Matching windows: **{total_matches:,}** (all matching windows inspectable)")
            if total_matches == 0:
                st.info("No eligible external test windows match the selected filter.")
            else:
                if total_matches == 1:
                    idx = 0
                    st.caption("Showing the single matching window (match 1 of 1, index 0).")
                else:
                    idx = int(
                        st.number_input(
                            f"Select window position (0 to {total_matches - 1:,})",
                            min_value=0,
                            max_value=total_matches - 1,
                            value=0,
                            step=1,
                            key=f"window_pos_{filt}",
                        )
                    )
                    st.caption(f"Inspecting match **{idx + 1:,} of {total_matches:,}** (zero-based index `{idx}`)")

                row = df.iloc[idx]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Window ID", str(int(row["window_id"])))
                c2.metric("Ground Truth", "DDoS (1)" if int(row["window_label"]) == 1 else "Benign (0)")
                c3.metric("Selected Pred", "DDoS (1)" if int(row["pred_selected"]) == 1 else "Benign (0)")
                c4.metric("DDoS Probability", f"{float(row[sel_prob_col]):.4f}")

                st.markdown("#### Predictions Across All 9 Models (Threshold = 0.50)")
                pcols = [c for c in test_preds.columns if c.startswith("prob__")]
                ptab = pd.DataFrame([
                    {
                        "Model__FeatureSet": c.replace("prob__", ""),
                        "DDoS_Probability": round(float(row[c]), 5),
                        "Prediction": "DDoS" if float(row[c]) >= 0.5 else "Benign",
                    }
                    for c in pcols
                ])
                show_dataframe(st, ptab, hide_index=True)

                st.markdown("#### Feature Values (Combined 24 features)")
                fvals = {f: float(row[f]) for f in schema["feature_sets"]["combined"]}
                show_dataframe(st, pd.DataFrame([{"Feature": k, "Value": v} for k, v in fvals.items()]), hide_index=True)

    elif page == "HPC & GPU Benchmarks":
        st.subheader("CPU Parallel Scaling (Sequential, OpenMP, MPI, Hybrid MPI+OpenMP)")
        st.info(
            "**Metric Interpretation:** `median_wall_s` and `speedup_wall` reflect end-to-end feature-extraction subprocess wall time "
            "(including index read, parallel graph extraction, MPI gather, and rank-0 CSV write), whereas `median_compute_s` and `speedup_compute` "
            "(such as 58.33× Hybrid and 60.26× MPI compute-only speedups) measure only the compute phase and **are not full-pipeline acceleration**. "
            "Dataset ZIP staging time is recorded separately and excluded from feature-extraction throughput. "
            "Multi-rank MPI/Hybrid `max_rss_kib` is unavailable via single-process `ru_maxrss` and shown as `Unavailable` (never zero)."
        )

        c1, c2 = st.columns(2)
        for col, fname, cap in [
            (c1, "hpc_wall_time.png", "End-to-End Wall Time"),
            (c2, "hpc_speedup.png", "Wall-Time Speedup vs Total CPU Cores"),
        ]:
            p = PLOTS_DIR / fname
            if p.exists():
                show_image(col, p, caption=cap)
        c3, c4 = st.columns(2)
        for col, fname, cap in [
            (c3, "hpc_efficiency.png", "Wall-Time Parallel Efficiency"),
            (c4, "hpc_throughput.png", "Peak Feature-Extraction Throughput (M flows/s, excludes staging)"),
        ]:
            p = PLOTS_DIR / fname
            if p.exists():
                show_image(col, p, caption=cap)

        if not hpc_sum.empty:
            st.markdown("#### Consolidated HPC Benchmark Summary (Median Across Repetitions)")
            disp_hpc = hpc_sum.copy()
            if "max_rss_kib" in disp_hpc.columns:
                disp_hpc["max_rss_kib"] = disp_hpc["max_rss_kib"].apply(
                    lambda v: f"{int(v):,}" if pd.notna(v) else "Unavailable (MPI multi-rank)"
                )
            show_dataframe(st, disp_hpc, hide_index=True)

        st.subheader("PyTorch MLP: CPU vs NVIDIA A100 80GB PCIe GPU")
        if gpu_info:
            st.caption(
                f"PyTorch {gpu_info.get('torch_version')} | CUDA build {gpu_info.get('cuda_build')} | "
                f"GPU: {gpu_info.get('gpu_name')} | Compute capability: {gpu_info.get('gpu_capability')}"
            )
        gp = PLOTS_DIR / "gpu_vs_cpu_mlp.png"
        if gp.exists():
            show_image(st, gp, caption="CPU vs A100 GPU MLP Training and Inference")
        if not gpu_bench.empty:
            st.caption(
                "Note: In `mlp_gpu_benchmarks.csv`, `peak_mem_alloc_mib` and `peak_mem_res_mib` are measured during GPU training; "
                "values of `0.0` in inference rows are placeholders indicating GPU inference memory was not measured (nor measured on CPU)."
            )
            show_dataframe(st, gpu_bench, hide_index=True)


if __name__ == "__main__":
    main()
