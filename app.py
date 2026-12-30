#!/usr/bin/env python3
"""Simple offline Streamlit dashboard for the Graph-Based DDoS & HPC project.
Displays saved datasets, code pipeline roadmap, graphs, HPC/ML stats, and Benign vs DDoS results.
"""
import inspect
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Graph-Based DDoS & HPC Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ML_DIR = RESULTS / "ml"
PLOTS_DIR = RESULTS / "plots"

CHART_BG = "#2F343D"
PLOT_BG = "#24272E"
TEXT_COL = "#E6E9EF"
GRID_COL = "#434A57"
ACCENT = "#4B8BBE"

MODEL_LABELS = {
    "Logistic_Regression": "Logistic Regression",
    "Random_Forest": "Random Forest",
    "MLP_PyTorch": "PyTorch MLP",
    "Dummy_Majority": "Dummy Majority",
}
SET_LABELS = {
    "flow_only": "Flow-only (7)",
    "graph_only": "Graph-only (17)",
    "combined": "Combined (24)",
    "none": "None",
}

PAGES = [
    "1. Dataset Overview",
    "2. Code Flow & Roadmap",
    "3. Visual Communication Graphs",
    "4. HPC Role & Stats",
    "5. ML Role & Stats",
    "6. Results: Benign vs DDoS",
]


def _st_version_tuple():
    parts = []
    for tok in getattr(st, "__version__", "0.0.0").split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _supports_string_width():
    return _st_version_tuple() >= (1, 50, 0)


def show_dataframe(container, df, alt=None, **kwargs):
    params = inspect.signature(container.dataframe).parameters
    call_kwargs = dict(kwargs)
    if _supports_string_width() and "width" in params:
        call_kwargs.setdefault("width", "stretch")
    elif "use_container_width" in params:
        call_kwargs.setdefault("use_container_width", True)
    if "alt" in params and alt:
        call_kwargs["alt"] = alt
    return container.dataframe(df, **call_kwargs)


def show_image(container, img_path, caption=None, alt=None):
    params = inspect.signature(container.image).parameters
    call_kwargs = {"caption": caption}
    if "alt" in params:
        call_kwargs["alt"] = alt or caption or "Project result chart"
    if _supports_string_width() and "width" in params:
        call_kwargs["width"] = "stretch"
    elif "use_container_width" in params:
        call_kwargs["use_container_width"] = True
    elif "use_column_width" in params:
        call_kwargs["use_column_width"] = True
    return container.image(str(img_path), **call_kwargs)


def show_pyplot(container, fig, alt=None):
    params = inspect.signature(container.pyplot).parameters
    call_kwargs = {}
    if _supports_string_width() and "width" in params:
        call_kwargs["width"] = "stretch"
    elif "use_container_width" in params:
        call_kwargs["use_container_width"] = True
    if "alt" in params and alt:
        call_kwargs["alt"] = alt
    return container.pyplot(fig, **call_kwargs)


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


def _extract_flow_counts(hpc_sum):
    if hpc_sum.empty or "dataset" not in hpc_sum.columns or "flows" not in hpc_sum.columns:
        return None, None
    tr_sub = hpc_sum.loc[hpc_sum["dataset"] == "train_2019", "flows"].dropna()
    te_sub = hpc_sum.loc[hpc_sum["dataset"] == "test_2018", "flows"].dropna()
    tr_flows = int(tr_sub.iloc[0]) if not tr_sub.empty else None
    te_flows = int(te_sub.iloc[0]) if not te_sub.empty else None
    return tr_flows, te_flows


def draw_dataset_balance_chart(tr_ben, tr_ddos, te_ben, te_ddos):
    """Draw a clean horizontal stacked bar chart comparing Benign vs DDoS shares."""
    tr_tot = max(tr_ben + tr_ddos, 1)
    te_tot = max(te_ben + te_ddos, 1)
    tr_b_pct, tr_d_pct = (tr_ben / tr_tot) * 100.0, (tr_ddos / tr_tot) * 100.0
    te_b_pct, te_d_pct = (te_ben / te_tot) * 100.0, (te_ddos / te_tot) * 100.0

    fig, ax = plt.subplots(figsize=(8.6, 2.3))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(PLOT_BG)

    labels = ["NF-CSE-CIC-IDS2018-v3 (Test)", "CIC-DDoS2019 (Train)"]
    ben_vals = [te_b_pct, tr_b_pct]
    ddos_vals = [te_d_pct, tr_d_pct]

    ax.barh(labels, ben_vals, color="#4CAF7D", height=0.48, label="Benign (0)")
    ax.barh(labels, ddos_vals, left=ben_vals, color="#E05D5D", height=0.48, label="DDoS (1)")

    ax.text(te_b_pct / 2, 0, f"{te_b_pct:.2f}%", va="center", ha="center", color="#FFFFFF", fontsize=9, fontweight="bold")
    ax.text(tr_b_pct / 2, 1, f"{tr_b_pct:.1f}%", va="center", ha="center", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    ax.text(tr_b_pct + tr_d_pct / 2, 1, f"{tr_d_pct:.1f}%", va="center", ha="center", color="#FFFFFF", fontsize=9, fontweight="bold")

    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Binary-Eligible Windows (%)", color=TEXT_COL)
    ax.tick_params(colors=TEXT_COL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    for t in leg.get_texts():
        t.set_color(TEXT_COL)
    ax.grid(axis="x", color=GRID_COL, alpha=0.4)
    fig.tight_layout()
    return fig


def draw_roadmap_diagram():
    """Draw a clean 6-stage code execution roadmap."""
    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)
    ax.axis("off")

    stages = [
        ("1. Raw Audit", "01-ddos-raw-\ndataset-audit.ipynb\n90.5M -> 89.4M flows"),
        ("2. 5s Windows", "Capture-aware\nflows.bin (64B)\nwindows.bin (32B)"),
        ("3. C++17 HPC", "feature_extractor_\nparallel.cpp\nSeq/OMP/MPI/Hybrid"),
        ("4. CPU ML", "prepare_ml_\nand_cpu.py\n24 features, LOCO"),
        ("5. A100 GPU", "run_mlp_gpu.py\nPyTorch SimpleMLP\nCPU vs A100 timing"),
        ("6. Dashboard", "app.py +\nverify_dashboard.py\nOffline inspection"),
    ]
    xs = np.linspace(0.08, 0.92, len(stages))
    bw, bh = 0.132, 0.56
    for i, (x, (title, body)) in enumerate(zip(xs, stages)):
        box = patches.FancyBboxPatch(
            (x - bw / 2, 0.22),
            bw,
            bh,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            linewidth=1.4,
            edgecolor=ACCENT,
            facecolor=PLOT_BG,
        )
        ax.add_patch(box)
        ax.text(x, 0.67, title, ha="center", va="center", color=ACCENT, fontsize=9.5, fontweight="bold")
        ax.text(x, 0.42, body, ha="center", va="center", color=TEXT_COL, fontsize=7.6)
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - bw / 2 - 0.012, 0.50),
                xytext=(x + bw / 2 + 0.012, 0.50),
                arrowprops=dict(arrowstyle="-|>", color=TEXT_COL, lw=1.5),
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(0.08, 0.92)
    fig.tight_layout()
    return fig


def draw_simple_graph(graph_obj, title):
    """Draw a small directed communication graph example."""
    nodes = graph_obj["nodes"]
    edges = graph_obj["edges"]
    n = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {node: (np.cos(a), np.sin(a)) for node, a in zip(nodes, angles)}

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(PLOT_BG)
    max_f = max((e["flows"] for e in edges), default=1)
    for e in edges:
        x1, y1 = pos[e["src"]]
        x2, y2 = pos[e["dst"]]
        lw = 0.7 + 2.6 * (e["flows"] / max_f)
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#9CA3AF", lw=lw, shrinkA=10, shrinkB=10, alpha=0.8),
        )
    xs = [pos[nd][0] for nd in nodes]
    ys = [pos[nd][1] for nd in nodes]
    node_col = "#E05D5D" if graph_obj["window_label"] == 1 else "#4CAF7D"
    ax.scatter(xs, ys, s=250, color=node_col, zorder=3, edgecolors=TEXT_COL, linewidths=1.1)
    for nd in nodes:
        x, y = pos[nd]
        ax.text(x, y, nd, ha="center", va="center", color="#FFFFFF", fontsize=7, fontweight="bold", zorder=4)
    ax.set_title(title, fontsize=9.5, color=TEXT_COL)
    ax.axis("off")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    return fig


def _render_external_warning(selected_meta, domain_shift):
    if not selected_meta:
        return
    em = selected_meta.get("external_test_metrics", {})
    if not em:
        return
    shift_text = "benign median nodes: 4 -> 130, benign median flows: 4 -> 206"
    if not domain_shift.empty and "feature" in domain_shift.columns:
        ds_map = domain_shift.set_index("feature")
        bits = []
        if "node_count" in ds_map.index:
            bits.append(f"benign median nodes: {int(ds_map.loc['node_count', 'tr_benign_med'])} -> {int(ds_map.loc['node_count', 'te_benign_med'])}")
        if "flow_count" in ds_map.index:
            bits.append(f"benign median flows: {int(ds_map.loc['flow_count', 'tr_benign_med'])} -> {int(ds_map.loc['flow_count', 'te_benign_med'])}")
        if bits:
            shift_text = ", ".join(bits)
    st.warning(
        f"**External Test Finding:** On untouched NF-CSE-CIC-IDS2018-v3 (53,799 windows, threshold 0.50), "
        f"the selected Random Forest scores **F1 = {em.get('f1', 0.0):.4f}**, **FPR = {em.get('fpr', 0.0) * 100:.2f}%**, "
        f"**Precision = {em.get('precision', 0.0) * 100:.2f}%**, **Recall = {em.get('recall', 0.0) * 100:.2f}%**, and "
        f"**Average Precision (AP) = {em.get('pr_auc_ap', 0.0):.4f}**. "
        f"**This model is not operationally suitable for live DDoS alerting.** "
        f"Large traffic scale shifts ({shift_text}; DDoS share 83.0% -> 3.19%) cause benign external traffic to be flagged."
    )


def render_dataset_overview(schema, hpc_sum):
    st.subheader("Overview of Both Network Traffic Datasets")
    tr_flows, te_flows = _extract_flow_counts(hpc_sum)
    cleaned_total = (tr_flows + te_flows) if (tr_flows is not None and te_flows is not None) else None

    tr_win = int(schema.get("train_windows", 10355)) if schema else 10355
    tr_ben = int(schema.get("train_benign", 1761)) if schema else 1761
    tr_ddos = int(schema.get("train_ddos", 8594)) if schema else 8594
    te_win = int(schema.get("test_total_windows", 72170)) if schema else 72170
    te_elig = int(schema.get("test_eligible_windows", 53799)) if schema else 53799
    te_ben = int(schema.get("test_benign", 52083)) if schema else 52083
    te_ddos = int(schema.get("test_ddos", 1716)) if schema else 1716
    te_excl = int(schema.get("test_excluded_other_attack", 18371)) if schema else 18371

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned Flows", f"{cleaned_total:,}" if cleaned_total is not None else "Unavailable")
    c2.metric("Total 5s Windows", f"{tr_win + te_win:,}")
    c3.metric("Binary ML Windows", f"{tr_win + te_elig:,}")
    c4.metric("Excluded Other-Attack", f"{te_excl:,}")

    ds_table = pd.DataFrame([
        {
            "Dataset": "CIC-DDoS2019",
            "Role": "Train / LOCO",
            "Cleaned Flows": f"{tr_flows:,}" if tr_flows is not None else "Unavailable",
            "Windows": tr_win,
            "ML Windows": tr_win,
            "Benign (0)": tr_ben,
            "DDoS (1)": tr_ddos,
            "Excluded (-1)": 0,
            "DDoS %": f"{(tr_ddos / max(tr_win, 1)) * 100:.1f}%",
        },
        {
            "Dataset": "NF-CSE-CIC-IDS2018-v3",
            "Role": "External Test",
            "Cleaned Flows": f"{te_flows:,}" if te_flows is not None else "Unavailable",
            "Windows": te_win,
            "ML Windows": te_elig,
            "Benign (0)": te_ben,
            "DDoS (1)": te_ddos,
            "Excluded (-1)": te_excl,
            "DDoS %": f"{(te_ddos / max(te_elig, 1)) * 100:.2f}%",
        },
    ])
    show_dataframe(st, ds_table, alt="Summary of CIC-DDoS2019 and NF-CSE-CIC-IDS2018-v3 datasets", hide_index=True)

    st.subheader("Benign vs DDoS Balance Across Both Datasets")
    bal_fig = draw_dataset_balance_chart(tr_ben, tr_ddos, te_ben, te_ddos)
    try:
        show_pyplot(st, bal_fig, alt="Class balance showing 83.0 percent DDoS in 2019 vs 3.19 percent in 2018")
    finally:
        plt.close(bal_fig)

    st.markdown(
        "- **Raw Audit:** 90,543,166 raw flow records were audited; 1,111,273 exact normalized duplicates were removed with zero arbitrary downsampling.\n"
        "- **5-Second Capture-Aware Windows:** Flows are grouped per capture day (`01-12` and `03-11` in 2019) using `[t, t + 5000) ms` intervals.\n"
        "- **Window Labelling Policy:** Pure benign windows = `0`, DDoS-present windows (no other attacks) = `1`, and other-attack windows (`18,371` in 2018) = `-1` (kept in HPC extraction, excluded from binary ML)."
    )


def render_code_roadmap():
    st.subheader("End-to-End Code Flow & Execution Roadmap")
    st.caption("Complete offline pipeline from raw network traffic archives to validated deliverables.")

    rfig = draw_roadmap_diagram()
    try:
        show_pyplot(st, rfig, alt="Six-stage project execution roadmap from raw audit to dashboard")
    finally:
        plt.close(rfig)

    stages = [
        (
            "Step 1 — Dataset Audit & Cleaning",
            "`docs/01-ddos-raw-dataset-audit.ipynb`",
            "Raw CIC-DDoS2019 & NF-CSE-CIC-IDS2018-v3 CSV/Parquet -> Cleaned Parquet & audit logs",
            "Normalizes IPv4 endpoints, converts timestamps and durations to milliseconds, and removes 1,111,273 exact duplicate records while preserving zero-byte/zero-duration and self-loop flows.",
        ),
        (
            "Step 2 — Binary Window Serialization",
            "Precomputed binary staging (`flows.bin`, `windows.bin`)",
            "Cleaned flow records -> `DDOSFLW1` (64 B flow record) & `DDOSWIN1` (32 B window index)",
            "Groups flows into non-overlapping 5-second capture-aware intervals and validates header magic, endianness, file sizes, and contiguous window ranges at compile time and runtime.",
        ),
        (
            "Step 3 — Parallel C++17 Graph Feature Extraction",
            "`src/feature_extractor_parallel.cpp` (`src/feature_extractor_v2.cpp` seq reference)",
            "`flows.bin` + `windows.bin` -> Deterministic window feature CSV (`33` features + 3 metadata columns)",
            "Builds one directed weighted graph per window, verifies exact flow/packet/byte conservation, and runs across Sequential, OpenMP (`dynamic, 4`), MPI (LPT greedy), and Hybrid (`MPI_THREAD_FUNNELED` + `MPI_Gatherv`).",
        ),
        (
            "Step 4 — PARAM Rudra Cluster Benchmarking",
            "`src/run_bench_single_node.sh`, `src/run_bench_multi_node.sh`, `src/bench_helper.py`",
            "SHA-256 verified `/tmp` binary data -> `results/hpc_benchmarks_summary.csv` (82 configs / 244 reps)",
            "Runs repeated benchmarks on Intel Xeon Gold 6240R nodes (1 node 48 CPUs, 2 nodes 80 CPUs), recording wall time, compute time, communication, CSV write time, and parity.",
        ),
        (
            "Step 5 — Cross-Dataset ML & NVIDIA A100 GPU Evaluation",
            "`src/prepare_ml_and_cpu.py` & `src/run_mlp_gpu.py`",
            "33 C++ features -> 24 cross-dataset features -> Saved models, predictions & `mlp_gpu_benchmarks.csv`",
            "Drops 7 byte features and 2 redundant out-averages, evaluates LR, Random Forest, and PyTorch MLP on 2019 LOCO and external 2018 test (threshold 0.50), and benchmarks CPU vs A100 GPU.",
        ),
        (
            "Step 6 — Reproducibility Audit & Offline Dashboard",
            "`app.py`, `src/verify_dashboard.py`, `src/verification_phase17_5/phase17_5_final_audit.py`",
            "Saved CSV/Parquet/JSON/PNG outputs -> Interactive inspection & 20/20 automated checks",
            "Reads saved deliverables only (no live packet capture or runtime training), checks schema/file manifests (`158/158` SHA-256), and verifies all pages cleanly.",
        ),
    ]

    for i in range(0, len(stages), 2):
        cols = st.columns(2)
        for col, (title, script, io_desc, desc) in zip(cols, stages[i : i + 2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(f"Files: {script}")
                    st.markdown(f"**Data Flow:** {io_desc}")
                    st.write(desc)


def render_visual_graphs(pilot_graphs, test_preds, schema):
    st.subheader("Visual Communication Graphs (5-Second Window Representation)")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**Nodes (V)**")
            st.write("Unique source and destination IPv4 addresses observed inside the 5-second window.")
    with c2:
        with st.container(border=True):
            st.markdown("**Directed Weighted Edges (E)**")
            st.write("Ordered host pairs `(src -> dst)`. Repeated flows aggregate total flows, packets, and bytes.")
    with c3:
        with st.container(border=True):
            st.markdown("**Self-Loops Excluded**")
            st.write("Flows where `src == dst` are counted separately (`self_loop_flows`) so loopback traffic does not skew topology.")

    if pilot_graphs:
        st.markdown("#### Verified Sample Window Graphs (`pilot/flows.bin`)")
        st.caption("IPv4 hosts are anonymized as n1..nK; arrow thickness reflects flow volume between host pairs.")
        cols = st.columns(len(pilot_graphs))
        for col, (_, g) in zip(cols, pilot_graphs.items()):
            with col:
                lbl = "DDoS Window" if g["window_label"] == 1 else "Benign Window"
                with st.container(border=True):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Label", "DDoS (1)" if g["window_label"] == 1 else "Benign (0)")
                    m2.metric("Flows", str(g["flow_count"]))
                    m3.metric("Nodes", str(g["node_count"]))
                    m4.metric("Edges", str(g["edge_count"]))
                    title = f"{lbl} (ID {g['window_id']}) | Density = {g['density']:.3f}"
                    gfig = draw_simple_graph(g, title)
                    try:
                        show_pyplot(col, gfig, alt=f"Sample directed graph for {lbl}")
                    finally:
                        plt.close(gfig)
    else:
        st.warning("Sample graph artifact (results/pilot_graph_samples.json) is not available.")

    if not test_preds.empty and schema:
        st.subheader("Feature Distribution Comparison (External Benign vs DDoS Windows)")
        feat_choice = st.selectbox("Select feature to visualize", schema["feature_sets"]["combined"], index=0)
        fig, ax = plt.subplots(figsize=(8.6, 3.3))
        fig.patch.set_facecolor(CHART_BG)
        ax.set_facecolor(PLOT_BG)
        try:
            b_vals = np.log1p(test_preds.loc[test_preds["window_label"] == 0, feat_choice].to_numpy())
            d_vals = np.log1p(test_preds.loc[test_preds["window_label"] == 1, feat_choice].to_numpy())
            ax.hist(b_vals, bins=40, density=True, alpha=0.65, label=f"Benign (n={len(b_vals):,})", color="#4CAF7D")
            ax.hist(d_vals, bins=40, density=True, alpha=0.65, label=f"DDoS (n={len(d_vals):,})", color="#E05D5D")
            ax.set_xlabel(f"log(1 + {feat_choice})", color=TEXT_COL)
            ax.set_ylabel("Density", color=TEXT_COL)
            ax.tick_params(colors=TEXT_COL)
            for spine in ax.spines.values():
                spine.set_color(GRID_COL)
            leg = ax.legend(facecolor=CHART_BG, edgecolor=GRID_COL)
            for txt in leg.get_texts():
                txt.set_color(TEXT_COL)
            ax.grid(True, color=GRID_COL, alpha=0.45)
            show_pyplot(st, fig, alt=f"External Benign vs DDoS histogram for {feat_choice}")
        finally:
            plt.close(fig)


def render_hpc_role(hpc_sum):
    st.subheader("Role of HPC Parallelism (PARAM Rudra Stats)")
    st.markdown(
        "- **Why HPC is Used:** Constructing graphs across 89.43 million flows sequentially takes ~8.43 s (2019) and ~9.78 s (2018). Because every 5-second window is independent, workers process separate windows concurrently.\n"
        "- **Four C++17 Execution Modes:** **Sequential** (1 CPU reference), **OpenMP** (shared-memory threads, `dynamic` chunk 4), **MPI** (LPT flow-balanced ranks across 1–2 nodes), and **Hybrid MPI+OpenMP**."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("2019 OpenMP (48T)", "22.81x Wall", "0.3695 s vs 8.4268 s")
    c2.metric("2019 Peak Throughput", "189.3M flows/s", "OpenMP 48 threads")
    c3.metric("2018 OpenMP (48T)", "8.01x Wall", "1.2205 s vs 9.7753 s")
    c4.metric("2-Node Compute Peak", "58.33x / 60.26x", "Compute-only (excludes I/O)")

    st.info(
        "**Key Distinction:** Wall speedup reflects the complete C++ run (reading index, building graphs, MPI gather, writing CSV). "
        "Two-node compute-only speedups (`58.33x` Hybrid / `60.26x` MPI) exclude MPI launch and serial CSV I/O and are **not full-pipeline speedups**. "
        "Multi-rank MPI memory (`max_rss_kib`) is **Unavailable** (never zero)."
    )

    if not hpc_sum.empty:
        st.markdown("#### Key Historical Configuration Stats (Median Across Runs)")
        key_rows = []
        targets = [
            ("train_2019", "seq", 1, 1, 1, "CIC-DDoS2019", "Sequential (1 CPU)"),
            ("train_2019", "omp", 1, 1, 48, "CIC-DDoS2019", "OpenMP (1 node, 48 threads)"),
            ("train_2019", "mpi", 2, 80, 1, "CIC-DDoS2019", "MPI (2 nodes, 80 ranks)"),
            ("train_2019", "hybrid", 2, 8, 10, "CIC-DDoS2019", "Hybrid (2 nodes, 8x10)"),
            ("test_2018", "seq", 1, 1, 1, "NF-CSE-CIC-IDS2018-v3", "Sequential (1 CPU)"),
            ("test_2018", "omp", 1, 1, 48, "NF-CSE-CIC-IDS2018-v3", "OpenMP (1 node, 48 threads)"),
            ("test_2018", "mpi", 2, 80, 1, "NF-CSE-CIC-IDS2018-v3", "MPI (2 nodes, 80 ranks)"),
            ("test_2018", "hybrid", 2, 8, 10, "NF-CSE-CIC-IDS2018-v3", "Hybrid (2 nodes, 8x10)"),
        ]
        for ds, mode, nodes, ranks, threads, ds_lbl, mode_lbl in targets:
            sub = hpc_sum[
                (hpc_sum["dataset"] == ds)
                & (hpc_sum["mode"] == mode)
                & (hpc_sum["alloc_nodes"] == nodes)
                & (hpc_sum["ranks"] == ranks)
                & (hpc_sum["threads"] == threads)
            ]
            if not sub.empty:
                r = sub.iloc[0]
                key_rows.append({
                    "Dataset": ds_lbl,
                    "Configuration": mode_lbl,
                    "CPUs": int(r["total_cpus"]),
                    "Wall Time (s)": round(float(r["median_wall_s"]), 4),
                    "Wall Speedup": f"{float(r['speedup_wall']):.2f}x",
                    "Compute Speedup": f"{float(r['speedup_compute']):.2f}x",
                    "Throughput (M flows/s)": round(float(r["flows_per_sec"]) / 1e6, 2),
                })
        if key_rows:
            show_dataframe(st, pd.DataFrame(key_rows), alt="Key HPC scaling configurations and speedups", hide_index=True)

    c1, c2 = st.columns(2)
    for col, fname, cap in [
        (c1, "hpc_wall_time.png", "End-to-End Wall Time"),
        (c2, "hpc_speedup.png", "Wall-Time Speedup vs CPU Cores"),
    ]:
        p = PLOTS_DIR / fname
        if p.exists():
            show_image(col, p, caption=cap, alt=cap)
    c3, c4 = st.columns(2)
    for col, fname, cap in [
        (c3, "hpc_efficiency.png", "Parallel Efficiency"),
        (c4, "hpc_throughput.png", "Flow Throughput (M flows/s, excludes staging)"),
    ]:
        p = PLOTS_DIR / fname
        if p.exists():
            show_image(col, p, caption=cap, alt=cap)

    if not hpc_sum.empty:
        with st.expander("View Full 82-Configuration HPC Benchmark Table"):
            disp_hpc = pd.DataFrame({
                "Dataset": hpc_sum["dataset"],
                "Mode": hpc_sum["mode"],
                "Nodes": hpc_sum["alloc_nodes"],
                "Ranks": hpc_sum["ranks"],
                "Threads": hpc_sum["threads"],
                "CPUs": hpc_sum["total_cpus"],
                "Wall Time (s)": hpc_sum["median_wall_s"].round(4),
                "Wall Speedup": hpc_sum["speedup_wall"].round(2),
                "Compute Speedup": hpc_sum["speedup_compute"].round(2),
                "Throughput (M flows/s)": (hpc_sum["flows_per_sec"] / 1e6).round(2),
                "Memory (KiB)": hpc_sum["max_rss_kib"].apply(lambda v: f"{int(v):,}" if pd.notna(v) else "Unavailable"),
            })
            show_dataframe(st, disp_hpc, alt="Complete 82-configuration HPC table", hide_index=True)


def render_ml_role(schema, gpu_info, gpu_bench):
    st.subheader("Role of Machine Learning & A100 GPU Acceleration")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**Three Models Compared**")
            st.write("Logistic Regression (linear baseline), Random Forest (200 trees, max depth 16), and PyTorch SimpleMLP (64 -> 32 -> 1, 3,713 params).")
    with c2:
        with st.container(border=True):
            st.markdown("**Three Feature Views (24 Features)**")
            st.write("Flow-only (7), Graph-only (17), and Combined (24). Nine of 33 C++ features were dropped (7 byte counts + 2 redundant averages).")
    with c3:
        with st.container(border=True):
            st.markdown("**Leakage-Safe Protocol & GPU**")
            st.write("2-fold Leave-One-Capture-Out on 2019 selects the model; A100 GPU benchmarks MLP tensor speed separately from C++ graph construction.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trained Configs", "9", "3 models x 3 feature sets")
    m2.metric("Decision Threshold", "0.50", "Fixed before external test")
    m3.metric("A100 Train Speedup", "1.02x", "1.634 s vs 1.667 s (40 epochs)")
    m4.metric("A100 Full-Batch Infer", "1.64x", "1.577 ms vs 2.591 ms (53,799)")

    if schema:
        st.markdown("#### 24 Cross-Dataset Predictors Used in ML")
        flow_list = schema["feature_sets"]["flow_only"]
        graph_list = schema["feature_sets"]["graph_only"]
        feat_rows = [{"Group": "Flow-only (7)", "Feature": f} for f in flow_list] + [
            {"Group": "Graph-only (17)", "Feature": f} for f in graph_list
        ]
        show_dataframe(st, pd.DataFrame(feat_rows), alt="List of 24 flow and graph predictors used in ML", hide_index=True)

    st.subheader("PyTorch MLP: CPU (4 Threads) vs NVIDIA A100 80GB PCIe GPU")
    if gpu_info:
        st.caption(f"PyTorch {gpu_info.get('torch_version')} | CUDA {gpu_info.get('cuda_build')} | {gpu_info.get('gpu_name')}")
    gp = PLOTS_DIR / "gpu_vs_cpu_mlp.png"
    if gp.exists():
        show_image(st, gp, caption="CPU vs NVIDIA A100 MLP training (batch 256) and inference scaling", alt="CPU vs A100 GPU MLP benchmark")
    if not gpu_bench.empty:
        disp_gpu = pd.DataFrame({
            "Feature Set": gpu_bench["feature_set"],
            "Device": gpu_bench["device"],
            "Phase": gpu_bench["phase"],
            "Batch Size": gpu_bench["batch_size"],
            "Total Time (s)": gpu_bench["total_s"].round(5),
            "Samples / sec": gpu_bench["samples_per_sec"].round(0),
        })
        show_dataframe(st, disp_gpu, alt="CPU vs NVIDIA A100 timing records", hide_index=True)


def render_benign_ddos_results(selected_meta, val_all, val_rank, ext_all, domain_shift, test_preds, schema):
    st.subheader("Benign vs DDoS Classification Results")
    em = selected_meta.get("external_test_metrics", {}) if selected_meta else {}

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("True Positives (DDoS)", f"{int(em.get('tp', 1715)):,} / 1,716", "99.94% Recall", delta_color="off")
    k2.metric("True Negatives (Benign)", f"{int(em.get('tn', 3657)):,} / 52,083")
    k3.metric("False Positives (Benign)", f"{int(em.get('fp', 48426)):,}", "92.98% FPR", delta_color="off")
    k4.metric("False Negatives (DDoS)", f"{int(em.get('fn', 1)):,}", "Threshold 0.50", delta_color="off")

    if not val_all.empty:
        dummy_rows = val_all[val_all["model"] == "Dummy_Majority"].copy()
        if not dummy_rows.empty:
            fold_map = {str(r["fold"]): float(r["f1"]) for _, r in dummy_rows.iterrows()}
            f_a = fold_map.get("LOCO_train0_val1", float(dummy_rows["f1"].iloc[0]))
            f_b = fold_map.get("LOCO_train1_val0", float(dummy_rows["f1"].iloc[-1]))
            dummy_mean_f1 = float(dummy_rows["f1"].mean())
            rf_mean_f1 = float(selected_meta.get("internal_val_summary", {}).get("mean_f1", 0.9233))
            st.info(
                f"**Internal Validation Baseline:** Because 83.0% of CIC-DDoS2019 windows are DDoS, an all-DDoS Dummy Majority classifier achieves "
                f"mean F1 = **{dummy_mean_f1:.4f}** (Fold A: {f_a:.6f}, Fold B: {f_b:.6f}). Only **Random Forest (Combined)** "
                f"(**{rf_mean_f1:.4f}**) exceeds it internally."
            )

    _render_external_warning(selected_meta, domain_shift)

    st.markdown("#### Internal Validation (CIC-DDoS2019 LOCO)")
    if not val_rank.empty:
        disp_val = val_rank.copy()
        disp_val["Model"] = disp_val["model"].map(lambda m: MODEL_LABELS.get(m, m))
        disp_val["Features"] = disp_val["feature_set"].map(lambda s: SET_LABELS.get(s, s))
        disp_val = disp_val[["Model", "Features", "mean_val_f1", "mean_val_ap", "mean_val_precision", "mean_val_recall", "mean_val_fpr", "mean_val_acc"]]
        disp_val.columns = ["Model", "Features", "F1", "Average Precision (AP)", "Precision", "Recall", "FPR", "Accuracy"]
        show_dataframe(st, disp_val.round(4), alt="Internal LOCO validation results", hide_index=True)

    st.markdown("#### External Test (NF-CSE-CIC-IDS2018-v3, 53,799 windows)")
    if not ext_all.empty:
        disp_ext = ext_all.copy()
        disp_ext["Model"] = disp_ext["model"].map(lambda m: MODEL_LABELS.get(m, m))
        disp_ext["Features"] = disp_ext["feature_set"].map(lambda s: SET_LABELS.get(s, s))
        disp_ext = disp_ext[["Model", "Features", "accuracy", "precision", "recall", "f1", "fpr", "pr_auc_ap", "tp", "fp", "tn", "fn"]]
        disp_ext.columns = ["Model", "Features", "Acc", "Prec", "Rec", "F1", "FPR", "Average Precision (AP)", "TP", "FP", "TN", "FN"]
        show_dataframe(st, disp_ext.round(4), alt="External test results for Benign vs DDoS", hide_index=True)

    st.caption("Average Precision (AP) is stepwise precision-recall score (saved CSV column pr_auc_ap), not trapezoidal PR-AUC.")

    p1 = PLOTS_DIR / "ml_detection_comparison_corrected.png"
    p2 = PLOTS_DIR / "confusion_matrix_selected.png"
    c1, c2 = st.columns([1.55, 1.0])
    if p1.exists():
        show_image(c1, p1, caption="Internal vs External F1 and Average Precision", alt="Model comparison chart")
    if p2.exists():
        show_image(c2, p2, caption="Selected Random Forest Confusion Matrix (Threshold = 0.50)", alt="Confusion matrix")

    if not domain_shift.empty:
        st.markdown("#### Why False Positives Spiked: Benign vs DDoS Median Feature Shift")
        disp_ds = domain_shift.rename(columns={
            "feature": "Feature",
            "tr_benign_med": "2019 Benign Median",
            "tr_ddos_med": "2019 DDoS Median",
            "te_benign_med": "2018 Benign Median",
            "te_ddos_med": "2018 DDoS Median",
        })
        show_dataframe(st, disp_ds, alt="Benign and DDoS median feature comparison", hide_index=True)

    st.subheader("Inspect Individual Benign or DDoS Windows")
    st.caption("Browse precomputed saved predictions from dashboard_test_predictions.parquet (threshold = 0.50; offline lookup only).")
    if test_preds.empty or not selected_meta or not schema:
        st.warning("Prediction or schema artifact is not available.")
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
        st.write(f"Matching windows: **{total_matches:,}**")
        if total_matches == 0:
            st.info("No eligible external test windows match the selected filter.")
        else:
            if total_matches == 1:
                idx = 0
                st.caption("Showing the single matching window (1 of 1).")
            else:
                idx = int(
                    st.number_input(
                        f"Select window index (0 to {total_matches - 1:,})",
                        min_value=0,
                        max_value=total_matches - 1,
                        value=0,
                        step=1,
                        key=f"window_pos_{filt}",
                    )
                )

            row = df.iloc[idx]
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Window ID", str(int(row["window_id"])))
            w2.metric("Actual Label", "DDoS (1)" if int(row["window_label"]) == 1 else "Benign (0)")
            w3.metric("Predicted (RF)", "DDoS (1)" if int(row["pred_selected"]) == 1 else "Benign (0)")
            w4.metric("DDoS Probability", f"{float(row[sel_prob_col]):.4f}")

            left, right = st.columns(2)
            with left:
                st.markdown("**All 9 Model Predictions (Threshold = 0.50)**")
                pcols = [c for c in test_preds.columns if c.startswith("prob__")]
                ptab = pd.DataFrame([
                    {
                        "Model / Features": c.replace("prob__", "").replace("__", " — "),
                        "Probability": round(float(row[c]), 4),
                        "Decision": "DDoS" if float(row[c]) >= 0.5 else "Benign",
                    }
                    for c in pcols
                ])
                show_dataframe(left, ptab, alt="Per-window predictions across 9 models", hide_index=True)

            with right:
                st.markdown("**Window Feature Values (24 Features)**")
                fvals = [{"Feature": f, "Value": round(float(row[f]), 4)} for f in schema["feature_sets"]["combined"]]
                show_dataframe(right, pd.DataFrame(fvals), alt="24 feature values for selected window", hide_index=True)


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

    st.title("Graph-Based DDoS Detection & HPC Analysis")
    st.caption(
        "C-DAC Delhi | Offline/replay-based presentation of saved datasets, PARAM Rudra benchmarks, and ML results (not live traffic monitoring)."
    )

    qp_page = st.query_params.get("page", PAGES[0]) if hasattr(st, "query_params") else PAGES[0]
    default_idx = PAGES.index(qp_page) if qp_page in PAGES else 0
    page = st.sidebar.radio("Project Sections", PAGES, index=default_idx)

    if page == PAGES[0]:
        render_dataset_overview(schema, hpc_sum)
    elif page == PAGES[1]:
        render_code_roadmap()
    elif page == PAGES[2]:
        render_visual_graphs(pilot_graphs, test_preds, schema)
    elif page == PAGES[3]:
        render_hpc_role(hpc_sum)
    elif page == PAGES[4]:
        render_ml_role(schema, gpu_info, gpu_bench)
    elif page == PAGES[5]:
        render_benign_ddos_results(selected_meta, val_all, val_rank, ext_all, domain_shift, test_preds, schema)


if __name__ == "__main__":
    main()
