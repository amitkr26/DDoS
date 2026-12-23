#!/usr/bin/env python3
"""Streamlit dashboard for the Hybrid MPI-OpenMP-GPU Graph-Based DDoS Detection project.
Loads compact saved deliverables only (no raw dataset loading or HPC execution required).
"""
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


def main():
    schema = load_json(str(ML_DIR / "feature_schema.json"))
    selected_meta = load_json(str(ML_DIR / "selected_model_meta.json"))
    gpu_info = load_json(str(ML_DIR / "gpu_device_info.json"))
    pilot_graphs = load_json(str(RESULTS / "pilot_graph_samples.json"))

    val_rank = load_csv(str(ML_DIR / "ml_selection_ranking.csv"))
    ext_all = load_csv(str(ML_DIR / "ml_external_test_all.csv"))
    hpc_sum = load_csv(str(RESULTS / "hpc_benchmarks_summary.csv"))
    gpu_bench = load_csv(str(ML_DIR / "mlp_gpu_benchmarks.csv"))
    test_preds = load_parquet(str(ML_DIR / "dashboard_test_predictions.parquet"))

    st.title("Hybrid MPI–OpenMP–GPU Graph-Based DDoS Detection")
    st.caption(
        "C-DAC Advanced Certificate Course in HPC (AI) | Offline/replay-based network traffic analysis "
        "on PARAM Rudra (CIC-DDoS2019 training → NF-CSE-CIC-IDS2018-v3 external testing)"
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
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Cleaned Flows", "89,431,893")
        col2.metric("Nonempty 5s Windows", "82,525")
        col3.metric("Binary ML Windows", "64,154")
        col4.metric("Selected Model", selected_meta.get("selected_model", "N/A").replace("_", " "))

        st.markdown("### Approved Pipeline")
        st.markdown(
            "Raw datasets → Audit & preprocessing → 5-second non-overlapping windows → "
            "Directed weighted communication graphs → Flow & graph feature extraction (33 candidate features) → "
            "Leakage-safe ML evaluation (LR, RF, PyTorch MLP) → HPC scaling (Sequential, OpenMP, MPI, Hybrid, A100 GPU) → "
            "Streamlit Dashboard"
        )

        st.markdown("### Verified Dataset Summary")
        ds_table = pd.DataFrame([
            {
                "Dataset": "CIC-DDoS2019 (Train / Dev)",
                "Cleaned Flows": "69,944,838",
                "Nonempty Windows": 10355,
                "Benign (0)": 1761,
                "DDoS (1)": 8594,
                "Excluded (-1)": 0,
                "DDoS Share": "83.0%",
            },
            {
                "Dataset": "NF-CSE-CIC-IDS2018-v3 (External Test)",
                "Cleaned Flows": "19,487,055",
                "Nonempty Windows": 72170,
                "Benign (0)": 52083,
                "DDoS (1)": 1716,
                "Excluded (-1)": 18371,
                "DDoS Share (Eligible)": "3.19%",
            },
        ])
        st.dataframe(ds_table, use_container_width=True, hide_index=True)

        if selected_meta:
            st.markdown("### Selected Final Model (Chosen via Internal Validation Only)")
            iv = selected_meta["internal_val_summary"]
            em = selected_meta["external_test_metrics"]
            st.info(
                f"**{selected_meta['selected_key']}** | Feature set: `{selected_meta['selected_feature_set']}` "
                f"({em['n_features']} features) | Threshold: `{selected_meta['threshold']}`\n\n"
                f"- Internal val (2019 LOCO) mean F1: **{iv['mean_f1']:.4f}**, PR-AUC: **{iv['mean_pr_auc_ap']:.4f}**, FPR: **{iv['mean_fpr']:.4f}**\n"
                f"- Untouched external test (2018) F1: **{em['f1']:.4f}**, PR-AUC: **{em['pr_auc_ap']:.4f}**, "
                f"Precision: **{em['precision']:.4f}**, Recall: **{em['recall']:.4f}**, FPR: **{em['fpr']:.4f}**"
            )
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

        if not test_preds.empty and schema:
            st.subheader("Feature Distribution on External Test Windows (Benign vs DDoS)")
            feat_choice = st.selectbox("Select feature to inspect", schema["feature_sets"]["combined"], index=0)
            fig, ax = plt.subplots(figsize=(8, 3.6))
            b_vals = np.log1p(test_preds.loc[test_preds["window_label"] == 0, feat_choice].to_numpy())
            d_vals = np.log1p(test_preds.loc[test_preds["window_label"] == 1, feat_choice].to_numpy())
            ax.hist(b_vals, bins=40, density=True, alpha=0.6, label="Benign (n=52,083)", color="#2ca02c")
            ax.hist(d_vals, bins=40, density=True, alpha=0.6, label="DDoS (n=1,716)", color="#d62728")
            ax.set_xlabel(f"log(1 + {feat_choice})")
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        if pilot_graphs:
            st.subheader("Verified Communication Graph Examples (from pilot/flows.bin)")
            st.caption("IPv4 endpoints are relabeled n1..nK; self-loop edges are excluded from graph topology per project policy.")
            cols = st.columns(len(pilot_graphs))
            for col, (name, g) in zip(cols, pilot_graphs.items()):
                with col:
                    lbl = "DDoS" if g["window_label"] == 1 else "Benign"
                    title = f"{lbl} Window (id={g['window_id']})\n{g['flow_count']} flows | {g['node_count']} nodes | {g['edge_count']} edges | density={g['density']:.3f}"
                    st.pyplot(draw_simple_graph(g, title))

    elif page == "ML Detection & Selected Model":
        st.subheader("Internal Validation Ranking (CIC-DDoS2019, Leave-One-Capture-Out)")
        if not val_rank.empty:
            st.dataframe(val_rank, use_container_width=True, hide_index=True)

        st.subheader("Untouched External Test Results (NF-CSE-CIC-IDS2018-v3, 53,799 windows)")
        if not ext_all.empty:
            st.dataframe(ext_all, use_container_width=True, hide_index=True)

        p1 = PLOTS_DIR / "ml_detection_comparison.png"
        p2 = PLOTS_DIR / "confusion_matrix_selected.png"
        c1, c2 = st.columns([1.6, 1.0])
        if p1.exists():
            c1.image(str(p1), caption="Internal Validation vs External Test Metrics", use_column_width=True)
        if p2.exists():
            c2.image(str(p2), caption="Selected Model External Test Confusion Matrix", use_column_width=True)

    elif page == "Window Inspector":
        st.subheader("Inspect Any Eligible External Test Window (NF-CSE-CIC-IDS2018-v3)")
        if test_preds.empty or not selected_meta:
            st.warning("Prediction artifact not available.")
        else:
            sel_prob_col = f"prob__{selected_meta['selected_key']}"
            filt = st.selectbox("Filter windows", ["All eligible", "True DDoS (1)", "True Benign (0)", "False Positives", "False Negatives", "True Positives"])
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

            st.write(f"Matching windows: **{len(df):,}**")
            if not df.empty:
                sample_df = df.head(200).reset_index(drop=True)
                idx = st.slider("Select window row (first 200 matches)", 0, len(sample_df) - 1, 0)
                row = sample_df.iloc[idx]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Window ID", str(int(row["window_id"])))
                c2.metric("Ground Truth", "DDoS (1)" if int(row["window_label"]) == 1 else "Benign (0)")
                c3.metric("Selected Pred", "DDoS (1)" if int(row["pred_selected"]) == 1 else "Benign (0)")
                c4.metric("DDoS Probability", f"{float(row[sel_prob_col]):.4f}")

                st.markdown("#### Predictions Across All 9 Models")
                pcols = [c for c in test_preds.columns if c.startswith("prob__")]
                ptab = pd.DataFrame([
                    {"Model__FeatureSet": c.replace("prob__", ""), "DDoS_Probability": round(float(row[c]), 5), "Prediction": "DDoS" if float(row[c]) >= 0.5 else "Benign"}
                    for c in pcols
                ])
                st.dataframe(ptab, use_container_width=True, hide_index=True)

                st.markdown("#### Feature Values (Combined 24 features)")
                fvals = {f: float(row[f]) for f in schema["feature_sets"]["combined"]}
                st.dataframe(pd.DataFrame([{"Feature": k, "Value": v} for k, v in fvals.items()]), use_container_width=True, hide_index=True)

    elif page == "HPC & GPU Benchmarks":
        st.subheader("CPU Parallel Scaling (Sequential, OpenMP, MPI, Hybrid MPI+OpenMP)")
        c1, c2 = st.columns(2)
        for col, fname, cap in [
            (c1, "hpc_wall_time.png", "End-to-End Wall Time"),
            (c2, "hpc_speedup.png", "Speedup vs Total CPU Cores"),
        ]:
            p = PLOTS_DIR / fname
            if p.exists():
                col.image(str(p), caption=cap, use_column_width=True)
        c3, c4 = st.columns(2)
        for col, fname, cap in [
            (c3, "hpc_efficiency.png", "Parallel Efficiency"),
            (c4, "hpc_throughput.png", "Peak Throughput (M flows/s)"),
        ]:
            p = PLOTS_DIR / fname
            if p.exists():
                col.image(str(p), caption=cap, use_column_width=True)

        if not hpc_sum.empty:
            st.markdown("#### Consolidated HPC Benchmark Summary (Median Across Repetitions)")
            st.dataframe(hpc_sum, use_container_width=True, hide_index=True)

        st.subheader("PyTorch MLP: CPU vs NVIDIA A100 80GB PCIe GPU")
        if gpu_info:
            st.caption(
                f"PyTorch {gpu_info.get('torch_version')} | CUDA build {gpu_info.get('cuda_build')} | "
                f"GPU: {gpu_info.get('gpu_name')} | Compute capability: {gpu_info.get('gpu_capability')}"
            )
        gp = PLOTS_DIR / "gpu_vs_cpu_mlp.png"
        if gp.exists():
            st.image(str(gp), caption="CPU vs A100 GPU MLP Training and Inference", use_column_width=True)
        if not gpu_bench.empty:
            st.dataframe(gpu_bench, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
