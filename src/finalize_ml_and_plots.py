#!/usr/bin/env python3
"""Consolidate ML + GPU + HPC benchmark results, apply leakage-safe model selection,
and generate essential research plots.
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SELECTION_ORDER_FS = {"flow_only": 0, "graph_only": 1, "combined": 2}


def fix_historical_seq_csv(path):
    """Parse historical sequential_timings_195658.csv whose first field was quoted."""
    rows = []
    if not path or not Path(path).exists():
        return pd.DataFrame()
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        for raw in reader:
            if not raw:
                continue
            if len(raw) == 5:
                ds, stage, rep = raw[0].split(",")
                wall, user, sys_s, rss = raw[1:5]
            elif len(raw) == 7:
                ds, stage, rep, wall, user, sys_s, rss = raw
            else:
                continue
            rows.append({
                "job_id": "195658_hist",
                "dataset": ds.strip(),
                "mode": "seq_hist_v2" if stage == "feature_extraction" else "staging_hist",
                "alloc_nodes": 1,
                "ranks": 1,
                "threads": 1,
                "total_cpus": 1,
                "schedule": "none",
                "repeat": int(rep),
                "stage": stage.strip(),
                "wall_seconds": float(wall),
                "user_seconds": float(user),
                "system_seconds": float(sys_s),
                "max_rss_kib": int(rss),
                "rss_scope": "process_hwm",
                "read_index_s": np.nan,
                "compute_s": np.nan,
                "comm_s": np.nan,
                "write_s": np.nan,
                "cpp_total_s": np.nan,
                "imbalance_ratio": 1.0,
                "min_rank_flows": np.nan,
                "max_rank_flows": np.nan,
                "unique_nodes": 1,
                "mpi_thread_level": 0,
                "windows": 10355 if ds.strip() == "train_2019" else 72170,
                "flows": 69944838 if ds.strip() == "train_2019" else 19487055,
                "host": "historical",
                "rc": 0,
            })
    return pd.DataFrame(rows)


def make_ml_summary(ml_dir: Path):
    val_sk = pd.read_csv(ml_dir / "ml_val_sklearn.csv")
    val_mlp = pd.read_csv(ml_dir / "ml_val_mlp.csv")
    val_all = pd.concat([val_sk, val_mlp], ignore_index=True)
    val_all.to_csv(ml_dir / "ml_internal_validation_all.csv", index=False)

    ext_sk = pd.read_csv(ml_dir / "ml_ext_sklearn.csv")
    ext_mlp = pd.read_csv(ml_dir / "ml_ext_mlp.csv")
    ext_all = pd.concat([ext_sk, ext_mlp], ignore_index=True)
    ext_all.to_csv(ml_dir / "ml_external_test_all.csv", index=False)

    # Aggregate internal validation across folds (EXCLUDE Dummy from selection)
    val_models = val_all[val_all["model"] != "Dummy_Majority"].copy()
    agg = (
        val_models.groupby(["model", "feature_set"], as_index=False)
        .agg(
            mean_val_f1=("f1", "mean"),
            std_val_f1=("f1", "std"),
            mean_val_ap=("pr_auc_ap", "mean"),
            mean_val_precision=("precision", "mean"),
            mean_val_recall=("recall", "mean"),
            mean_val_fpr=("fpr", "mean"),
            mean_val_acc=("accuracy", "mean"),
            mean_infer_s=("infer_s", "mean"),
            n_features=("n_features", "first"),
        )
    )
    agg["std_val_f1"] = agg["std_val_f1"].fillna(0.0)
    agg["fs_order"] = agg["feature_set"].map(SELECTION_ORDER_FS)
    # Pre-declared selection rule: highest mean internal val F1 -> mean PR-AUC -> lowest FPR -> simpler feature set -> lowest infer_s
    agg = agg.sort_values(
        by=["mean_val_f1", "mean_val_ap", "mean_val_fpr", "fs_order", "mean_infer_s"],
        ascending=[False, False, True, True, True],
    ).reset_index(drop=True)
    agg.drop(columns=["fs_order"]).to_csv(ml_dir / "ml_selection_ranking.csv", index=False)

    winner = agg.iloc[0]
    sel_model = str(winner["model"])
    sel_fs = str(winner["feature_set"])
    sel_key = f"{sel_model}__{sel_fs}"

    # Look up winner's untouched external test row
    ext_row = ext_all[(ext_all["model"] == sel_model) & (ext_all["feature_set"] == sel_fs)].iloc[0]

    schema = json.loads((ml_dir / "feature_schema.json").read_text())
    selected_meta = {
        "selection_rule": (
            "Highest mean internal validation positive-class F1 on CIC-DDoS2019; "
            "tie-breakers: higher mean PR-AUC (AP), lower mean FPR, simpler feature set, lower inference time. "
            "External test set (NF-CSE-CIC-IDS2018-v3) was NOT used for selection, threshold, scaling, or feature choice."
        ),
        "selected_model": sel_model,
        "selected_feature_set": sel_fs,
        "selected_key": sel_key,
        "features": schema["feature_sets"][sel_fs],
        "threshold": 0.5,
        "artifact_file": f"models/{sel_key}.{'pt' if sel_model == 'MLP_PyTorch' else 'joblib'}",
        "internal_val_summary": {
            "mean_f1": float(winner["mean_val_f1"]),
            "std_f1": float(winner["std_val_f1"]),
            "mean_pr_auc_ap": float(winner["mean_val_ap"]),
            "mean_precision": float(winner["mean_val_precision"]),
            "mean_recall": float(winner["mean_val_recall"]),
            "mean_fpr": float(winner["mean_val_fpr"]),
            "mean_accuracy": float(winner["mean_val_acc"]),
        },
        "external_test_metrics": {
            k: (int(ext_row[k]) if k in {"tp", "tn", "fp", "fn", "n_features"} else float(ext_row[k]))
            for k in ["accuracy", "precision", "recall", "f1", "fpr", "pr_auc_ap", "tp", "tn", "fp", "fn", "n_features"]
        },
    }
    (ml_dir / "selected_model_meta.json").write_text(json.dumps(selected_meta, indent=2))

    # Build combined predictions table for dashboard (all 53,799 eligible external test windows)
    sk_probs = np.load(ml_dir / "sklearn_ext_probs.npz")
    mlp_probs = np.load(ml_dir / "mlp_ext_probs.npz")
    prob_df = pd.DataFrame()
    for k in sorted(list(sk_probs.files) + list(mlp_probs.files)):
        arr = sk_probs[k] if k in sk_probs.files else mlp_probs[k]
        prob_df[f"prob__{k}"] = arr.astype(np.float32)

    test_elig = pd.read_parquet(ml_dir / "test_2018_fingerprints_eligible.parquet")
    dash_test = pd.concat([test_elig.reset_index(drop=True), prob_df.reset_index(drop=True)], axis=1)
    dash_test.to_parquet(ml_dir / "dashboard_test_predictions.parquet", index=False)

    print(f"SELECTED MODEL (from internal val only): {sel_key}")
    print(f"  Internal val mean F1={winner['mean_val_f1']:.4f}, AP={winner['mean_val_ap']:.4f}, FPR={winner['mean_val_fpr']:.4f}")
    print(f"  External test F1={ext_row['f1']:.4f}, AP={ext_row['pr_auc_ap']:.4f}, Prec={ext_row['precision']:.4f}, Rec={ext_row['recall']:.4f}, FPR={ext_row['fpr']:.4f}")
    return agg, ext_all, selected_meta


def consolidate_hpc(bench_csvs, hist_csv: Path, out_dir: Path):
    frames = []
    hist_df = fix_historical_seq_csv(hist_csv)
    if not hist_df.empty:
        frames.append(hist_df)

    for p in bench_csvs:
        if Path(p).exists():
            df = pd.read_csv(p)
            frames.append(df)

    if not frames:
        print("WARNING: No HPC benchmark CSV files found.")
        return pd.DataFrame(), pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(out_dir / "hpc_benchmarks_all_reps.csv", index=False)

    # Summarize principal feature_extraction runs using median across repetitions
    fe = raw[(raw["stage"] == "feature_extraction") & (raw["rc"] == 0)].copy()
    summary = (
        fe.groupby(["dataset", "mode", "alloc_nodes", "ranks", "threads", "total_cpus", "schedule"], as_index=False)
        .agg(
            n_reps=("repeat", "count"),
            median_wall_s=("wall_seconds", "median"),
            min_wall_s=("wall_seconds", "min"),
            max_wall_s=("wall_seconds", "max"),
            median_compute_s=("compute_s", "median"),
            median_comm_s=("comm_s", "median"),
            median_write_s=("write_s", "median"),
            median_read_index_s=("read_index_s", "median"),
            median_cpp_total_s=("cpp_total_s", "median"),
            median_imbalance=("imbalance_ratio", "median"),
            max_rss_kib=("max_rss_kib", "max"),
            unique_nodes=("unique_nodes", "max"),
            flows=("flows", "first"),
            windows=("windows", "first"),
        )
    )

    # Compute speedup & efficiency relative to matching same-binary sequential baseline (mode == 'seq')
    seq_base = {}
    for ds in summary["dataset"].unique():
        sub = summary[(summary["dataset"] == ds) & (summary["mode"] == "seq")]
        if not sub.empty:
            seq_base[ds] = float(sub["median_wall_s"].iloc[0])
        else:
            sub_h = summary[(summary["dataset"] == ds) & (summary["mode"] == "seq_hist_v2")]
            if not sub_h.empty:
                seq_base[ds] = float(sub_h["median_wall_s"].iloc[0])

    seq_cpp_base = {}
    for ds in summary["dataset"].unique():
        sub = summary[(summary["dataset"] == ds) & (summary["mode"] == "seq")]
        if not sub.empty and pd.notna(sub["median_cpp_total_s"].iloc[0]):
            seq_cpp_base[ds] = float(sub["median_cpp_total_s"].iloc[0])

    def calc_metrics(row):
        ds = row["dataset"]
        base = seq_base.get(ds, np.nan)
        w = row["median_wall_s"]
        cpus = row["total_cpus"]
        sp = base / w if (pd.notna(base) and w > 0) else np.nan
        eff = sp / cpus if (pd.notna(sp) and cpus > 0) else np.nan
        # Compute-only speedup if available
        cbase = seq_cpp_base.get(ds, np.nan)
        comp = row["median_compute_s"]
        # Use seq compute_s for compute-only speedup
        if ds in seq_cpp_base:
            sub_s = summary[(summary["dataset"] == ds) & (summary["mode"] == "seq")]
            if not sub_s.empty and pd.notna(sub_s["median_compute_s"].iloc[0]) and pd.notna(comp) and comp > 0:
                csp = float(sub_s["median_compute_s"].iloc[0]) / comp
            else:
                csp = np.nan
        else:
            csp = np.nan
        return pd.Series({
            "seq_ref_wall_s": base,
            "speedup_wall": sp,
            "efficiency_wall": eff,
            "speedup_compute": csp,
            "flows_per_sec": row["flows"] / w if w > 0 else np.nan,
            "windows_per_sec": row["windows"] / w if w > 0 else np.nan,
        })

    derived = summary.apply(calc_metrics, axis=1)
    summary = pd.concat([summary, derived], axis=1)
    summary = summary.sort_values(["dataset", "mode", "alloc_nodes", "total_cpus", "ranks"]).reset_index(drop=True)
    summary.to_csv(out_dir / "hpc_benchmarks_summary.csv", index=False)
    print(f"Consolidated {len(raw)} raw timing rows into {len(summary)} benchmark configurations.")
    return raw, summary


def make_plots(hpc_sum: pd.DataFrame, val_agg: pd.DataFrame, ext_all: pd.DataFrame,
               selected_meta: dict, gpu_df: pd.DataFrame, plots_dir: Path):
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})

    palette = {
        "seq": "#333333",
        "omp": "#1f77b4",
        "mpi": "#ff7f0e",
        "hybrid": "#2ca02c",
        "mpi_2n": "#d62728",
        "hybrid_2n": "#9467bd",
    }
    labels_map = {
        "seq": "Sequential (1 CPU)",
        "omp": "OpenMP (1 node)",
        "mpi": "MPI (1 node)",
        "hybrid": "Hybrid MPI+OMP (1 node)",
        "mpi_2n": "MPI (2 nodes)",
        "hybrid_2n": "Hybrid MPI+OMP (2 nodes)",
    }

    if not hpc_sum.empty:
        # Tag 2-node MPI/Hybrid rows cleanly so 1-node and 2-node plot separately
        hpc_plot = hpc_sum.copy()
        hpc_plot["plot_mode"] = hpc_plot.apply(
            lambda r: f"{r['mode']}_2n" if (r["alloc_nodes"] == 2 and r["mode"] in {"mpi", "hybrid"}) else r["mode"],
            axis=1,
        )

        # 1. Execution time comparison (wall time, median)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, ds, title in zip(axes, ["train_2019", "test_2018"], ["CIC-DDoS2019 (69.9M flows)", "NF-CSE-CIC-IDS2018-v3 (19.5M flows)"]):
            sub = hpc_plot[(hpc_plot["dataset"] == ds) & (hpc_plot["schedule"].isin(["none", "dynamic"]))]
            for mode in ["omp", "mpi", "hybrid", "mpi_2n", "hybrid_2n"]:
                m = sub[sub["plot_mode"] == mode].groupby("total_cpus", as_index=False)["median_wall_s"].min().sort_values("total_cpus")
                if not m.empty:
                    ax.plot(m["total_cpus"], m["median_wall_s"], marker="o", label=labels_map[mode], color=palette[mode])
            seq = sub[sub["plot_mode"] == "seq"]
            if not seq.empty:
                ax.axhline(seq["median_wall_s"].iloc[0], ls="--", color=palette["seq"], label="Sequential (1 CPU)")
            ax.set_title(title)
            ax.set_xlabel("Total CPU cores (ranks × threads)")
            ax.set_ylabel("Median wall time (s)")
            ax.grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("End-to-End Feature Extraction Wall Time Comparison")
        fig.savefig(plots_dir / "hpc_wall_time.png")
        plt.close(fig)

        # 2. Speedup vs CPU count
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, ds, title in zip(axes, ["train_2019", "test_2018"], ["CIC-DDoS2019 (69.9M flows)", "NF-CSE-CIC-IDS2018-v3 (19.5M flows)"]):
            sub = hpc_plot[(hpc_plot["dataset"] == ds) & (hpc_plot["schedule"].isin(["none", "dynamic"]))]
            for mode in ["omp", "mpi", "hybrid", "mpi_2n", "hybrid_2n"]:
                m = sub[sub["plot_mode"] == mode].groupby("total_cpus", as_index=False)["speedup_wall"].max().sort_values("total_cpus")
                if not m.empty:
                    ax.plot(m["total_cpus"], m["speedup_wall"], marker="o", label=labels_map[mode], color=palette[mode])
            ax.set_title(title)
            ax.set_xlabel("Total CPU cores (ranks × threads)")
            ax.set_ylabel("Speedup (vs matching Sequential)")
            ax.grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("Speedup Scaling Across Parallel Execution Modes")
        fig.savefig(plots_dir / "hpc_speedup.png")
        plt.close(fig)

        # 3. Parallel efficiency vs CPU count
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, ds, title in zip(axes, ["train_2019", "test_2018"], ["CIC-DDoS2019 (69.9M flows)", "NF-CSE-CIC-IDS2018-v3 (19.5M flows)"]):
            sub = hpc_plot[(hpc_plot["dataset"] == ds) & (hpc_plot["schedule"].isin(["none", "dynamic"]))]
            for mode in ["omp", "mpi", "hybrid", "mpi_2n", "hybrid_2n"]:
                m = sub[sub["plot_mode"] == mode].groupby("total_cpus", as_index=False)["efficiency_wall"].max().sort_values("total_cpus")
                if not m.empty:
                    ax.plot(m["total_cpus"], m["efficiency_wall"], marker="o", label=labels_map[mode], color=palette[mode])
            ax.axhline(1.0, ls=":", color="gray", label="Ideal (1.0)")
            ax.set_title(title)
            ax.set_xlabel("Total CPU cores (ranks × threads)")
            ax.set_ylabel("Parallel Efficiency (Speedup / CPUs)")
            ax.grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("Parallel Efficiency vs Total CPU Cores")
        fig.savefig(plots_dir / "hpc_efficiency.png")
        plt.close(fig)

        # 4. Throughput comparison (flows/sec)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        for ax, ds, title in zip(axes, ["train_2019", "test_2018"], ["CIC-DDoS2019 (69.9M flows)", "NF-CSE-CIC-IDS2018-v3 (19.5M flows)"]):
            sub = hpc_plot[(hpc_plot["dataset"] == ds) & (hpc_plot["schedule"].isin(["none", "dynamic"]))]
            best_by_mode = []
            for mode in ["seq", "omp", "mpi", "hybrid", "mpi_2n", "hybrid_2n"]:
                m = sub[sub["plot_mode"] == mode].sort_values("flows_per_sec", ascending=False)
                if not m.empty:
                    top = m.iloc[0]
                    best_by_mode.append((f"{mode}\n({int(top['ranks'])}×{int(top['threads'])})", top["flows_per_sec"] / 1e6, palette.get(mode, "gray")))
            if best_by_mode:
                names, vals, cols = zip(*best_by_mode)
                bars = ax.bar(names, vals, color=cols)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}M", ha="center", va="bottom", fontsize=8)
            ax.set_title(title)
            ax.set_ylabel("Peak throughput (M flows / s)")
            ax.grid(True, axis="y", alpha=0.3)
        fig.suptitle("Peak Flow Processing Throughput by Execution Mode")
        fig.savefig(plots_dir / "hpc_throughput.png")
        plt.close(fig)

    # 5. ML Detection Metrics Comparison (Internal Val vs External Test)
    models_plot = ext_all[ext_all["model"] != "Dummy_Majority"].copy()
    models_plot["label"] = (
        models_plot["model"].replace({"Logistic_Regression": "LR", "Random_Forest": "RF", "MLP_PyTorch": "MLP"})
        + "\n(" + models_plot["feature_set"].str.replace("_only", "") + ")"
    )
    val_map = val_agg.set_index(["model", "feature_set"])
    models_plot["val_f1"] = [val_map.loc[(r.model, r.feature_set), "mean_val_f1"] for r in models_plot.itertuples()]
    models_plot["val_ap"] = [val_map.loc[(r.model, r.feature_set), "mean_val_ap"] for r in models_plot.itertuples()]

    x = np.arange(len(models_plot))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].bar(x - width / 2, models_plot["val_f1"], width, label="Internal Val F1 (2019 LOCO)", color="#1f77b4")
    axes[0].bar(x + width / 2, models_plot["f1"], width, label="External Test F1 (2018)", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_plot["label"], fontsize=7, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Positive-class F1-score")
    axes[0].set_title("F1-score: Internal Validation vs External Test")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x - width / 2, models_plot["val_ap"], width, label="Internal Val PR-AUC (2019 LOCO)", color="#2ca02c")
    axes[1].bar(x + width / 2, models_plot["pr_auc_ap"], width, label="External Test PR-AUC (2018)", color="#d62728")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models_plot["label"], fontsize=7, rotation=20, ha="right")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("PR-AUC (Average Precision)")
    axes[1].set_title("PR-AUC: Internal Validation vs External Test")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Detection Performance Across All 9 Model–Feature Configurations")
    fig.savefig(plots_dir / "ml_detection_comparison.png")
    plt.close(fig)

    # 6. Confusion matrix for selected model (External Test)
    cm_m = selected_meta["external_test_metrics"]
    cm = np.array([[cm_m["tn"], cm_m["fp"]], [cm_m["fn"], cm_m["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Benign (0)", "Pred DDoS (1)"])
    ax.set_yticklabels(["True Benign (0)", "True DDoS (1)"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / cm[i].sum() if cm[i].sum() > 0 else 0.0
            ax.text(j, i, f"{cm[i, j]:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11, fontweight="bold")
    ax.set_title(f"External Test Confusion Matrix\nSelected: {selected_meta['selected_key']} (thr=0.50)")
    fig.savefig(plots_dir / "confusion_matrix_selected.png")
    plt.close(fig)

    # 7. CPU vs GPU MLP benchmark
    if gpu_df is not None and not gpu_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        # Training median total time (with H2D vs Compute stacked)
        tr = gpu_df[gpu_df["phase"] == "train"].groupby(["feature_set", "device"], as_index=False).agg(
            h2d_s=("h2d_s", "median"),
            compute_s=("compute_s", "median"),
            total_s=("total_s", "median"),
        )
        tr_comb = tr.copy()
        fsets = ["flow_only", "graph_only", "combined"]
        x = np.arange(len(fsets))
        w = 0.35
        for idx, dev, col, lbl in [(0, "cpu", "#1f77b4", "CPU"), (1, "gpu_a100", "#2ca02c", "NVIDIA A100 GPU")]:
            sub = tr_comb[tr_comb["device"] == dev].set_index("feature_set").reindex(fsets)
            if sub["total_s"].notna().any():
                off = x + (idx - 0.5) * w
                axes[0].bar(off, sub["compute_s"], w, color=col, label=f"{lbl} compute")
                axes[0].bar(off, sub["h2d_s"], w, bottom=sub["compute_s"], color=col, alpha=0.45, hatch="//", label=f"{lbl} H2D")
                for xi, tot in zip(off, sub["total_s"]):
                    axes[0].text(xi, tot, f"{tot:.2f}s", ha="center", va="bottom", fontsize=7.5)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(fsets)
        axes[0].set_ylabel("Median training time (s), 40 epochs")
        axes[0].set_title("PyTorch MLP Training: CPU vs A100 GPU")
        axes[0].legend(fontsize=7.5)
        axes[0].grid(True, axis="y", alpha=0.3)

        # Inference throughput vs batch size (combined features)
        inf = gpu_df[(gpu_df["phase"] == "inference") & (gpu_df["feature_set"] == "combined")].groupby(
            ["batch_size", "device"], as_index=False
        ).agg(samples_per_sec=("samples_per_sec", "median"), total_s=("total_s", "median"))
        for dev, col, lbl in [("cpu", "#1f77b4", "CPU"), ("gpu_a100", "#2ca02c", "NVIDIA A100 GPU")]:
            sub = inf[inf["device"] == dev].sort_values("batch_size")
            if not sub.empty:
                axes[1].plot(sub["batch_size"].astype(str), sub["samples_per_sec"] / 1e6, marker="o", color=col, label=lbl)
        axes[1].set_xlabel("Inference batch size (windows)")
        axes[1].set_ylabel("Throughput (M windows / s)")
        axes[1].set_title("MLP Inference Throughput (Combined, 53,799 windows)")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)
        fig.suptitle("PyTorch MLP: CPU vs NVIDIA A100 80GB PCIe Benchmark")
        fig.savefig(plots_dir / "gpu_vs_cpu_mlp.png")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml-dir", required=True)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--bench-csv", action="append", default=[])
    ap.add_argument("--hist-seq-csv", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ml_dir = Path(args.ml_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_agg, ext_all, selected_meta = make_ml_summary(ml_dir)
    bench_list = args.bench_csv if args.bench_csv else sorted(glob.glob(str(Path(args.logs_dir) / "hpc_bench_*.csv")))
    _, hpc_sum = consolidate_hpc(bench_list, Path(args.hist_seq_csv) if args.hist_seq_csv else None, out_dir)
    gpu_path = ml_dir / "mlp_gpu_benchmarks.csv"
    gpu_df = pd.read_csv(gpu_path) if gpu_path.exists() else pd.DataFrame()
    make_plots(hpc_sum, val_agg, ext_all, selected_meta, gpu_df, out_dir / "plots")
    print("FINALIZE_RESULTS_AND_PLOTS_PASSED")


if __name__ == "__main__":
    main()
