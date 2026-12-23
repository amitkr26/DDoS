#!/usr/bin/env python3
"""Phase 11 & 12 (part 1): Build ML-ready fingerprint datasets from verified HPC outputs,
run leakage-safe internal validation + final refit + external test for Logistic Regression
and Random Forest, and export train-only-scaled .npz arrays for PyTorch MLP (CPU + GPU).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

SEED = 42
CAPTURE_MAP = {"01-12": 0, "03-11": 1, "NF-CICIDS2018-v3": 2}

META_COLS = ["dataset_code", "capture_code", "window_id"]

# 7 byte-derived features excluded conservatively for primary cross-dataset ML
# due to unverified exporter byte-counting semantics across CICFlowMeter / NFStream.
EXCLUDED_BYTE_FEATURES = [
    "mean_in_bytes", "mean_out_bytes", "max_in_bytes", "max_out_bytes",
    "total_bytes", "mean_bytes", "std_bytes",
]

# 2 mathematically redundant features (always equal to their "in" counterparts
# in any directed graph with self-loop edges excluded).
EXCLUDED_REDUNDANT_FEATURES = [
    "mean_out_degree",
    "mean_out_packets",
]

FLOW_FEATURES = [
    "flow_count",
    "total_packets", "mean_packets", "std_packets",
    "mean_duration_ms", "std_duration_ms", "max_duration_ms",
]

GRAPH_FEATURES = [
    "unique_sources", "unique_destinations",
    "node_count", "edge_count",
    "mean_in_degree", "max_in_degree", "max_out_degree",
    "std_in_degree", "std_out_degree", "density",
    "mean_in_packets", "max_in_packets", "max_out_packets",
    "source_entropy", "destination_entropy",
    "source_concentration", "destination_concentration",
]

COMBINED_FEATURES = FLOW_FEATURES + GRAPH_FEATURES

FEATURE_SETS = {
    "flow_only": FLOW_FEATURES,
    "graph_only": GRAPH_FEATURES,
    "combined": COMBINED_FEATURES,
}

LEAKAGE_FORBIDDEN = {
    "dataset_code", "capture_code", "window_id", "timestamp", "absolute_timestamp",
    "source_file", "src_ip", "dst_ip", "attack_type", "window_label",
    "ddos_fraction", "benign_flow_count", "ddos_flow_count",
    "other_attack_flow_count", "primary_eligible", "capture_id",
}


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "pr_auc_ap": ap,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def load_and_align(features_csv, labels_parquet, dataset_code, expected_rows, expected_flows):
    feat = pd.read_csv(features_csv)
    assert len(feat.columns) == 36, f"Expected 36 columns, got {len(feat.columns)}"
    assert len(feat) == expected_rows, f"Expected {expected_rows} rows, got {len(feat)}"
    assert feat.duplicated(subset=META_COLS).sum() == 0, "Duplicate feature keys"
    assert (feat["dataset_code"] == dataset_code).all(), "Unexpected dataset_code"

    lbl = pq.read_table(labels_parquet).to_pandas()
    assert len(lbl) == expected_rows, f"Expected {expected_rows} label rows, got {len(lbl)}"
    lbl = lbl.copy()
    lbl["dataset_code"] = dataset_code
    lbl["capture_code"] = lbl["capture_id"].map(CAPTURE_MAP)
    assert lbl["capture_code"].isna().sum() == 0, "Unmapped capture_id"
    lbl["capture_code"] = lbl["capture_code"].astype(int)
    assert lbl.duplicated(subset=META_COLS).sum() == 0, "Duplicate label keys"

    # Keep only safe alignment/label columns from labels file
    lbl_keep = META_COLS + ["window_label", "flow_count"]
    merged = feat.merge(lbl[lbl_keep], on=META_COLS, how="inner", suffixes=("", "_lbl"))
    assert len(merged) == expected_rows, f"Join mismatch: {len(merged)} vs {expected_rows}"
    assert (merged["flow_count"] == merged["flow_count_lbl"]).all(), "Flow count mismatch"
    assert int(merged["flow_count"].sum()) == expected_flows, "Total flow count mismatch"
    merged = merged.drop(columns=["flow_count_lbl"])

    # Verify all 33 candidate features are finite and non-negative
    cand_cols = [c for c in feat.columns if c not in META_COLS]
    assert len(cand_cols) == 33
    arr = merged[cand_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(arr).all(), "Non-finite feature value found"
    assert (arr >= 0).all(), "Negative feature value found"

    # Verify mathematical redundancy before excluding mean_out_degree / mean_out_packets
    deg_diff = float(np.max(np.abs(merged["mean_in_degree"] - merged["mean_out_degree"])))
    pkt_diff = float(np.max(np.abs(merged["mean_in_packets"] - merged["mean_out_packets"])))
    print(f"  Redundancy check (ds={dataset_code}): max|mean_in_deg-mean_out_deg|={deg_diff:.3e}, max|mean_in_pkt-mean_out_pkt|={pkt_diff:.3e}")
    assert deg_diff < 1e-12 and pkt_diff < 1e-12, "Unexpected mean degree/packet asymmetry"

    return merged.sort_values(META_COLS).reset_index(drop=True)


def make_internal_splits(train_df):
    """Prefer bidirectional leave-one-capture-out (LOCO) if both captures have both classes.
    Otherwise fall back to chronological blocked 70/30 split inside each capture.
    """
    caps = sorted(train_df["capture_code"].unique())
    print("Training capture class counts:")
    cap_ok = len(caps) == 2
    for c in caps:
        vc = train_df.loc[train_df["capture_code"] == c, "window_label"].value_counts().to_dict()
        print(f"  capture_code={c}: {vc}")
        if 0 not in vc or 1 not in vc:
            cap_ok = False

    splits = []
    if cap_ok:
        c0, c1 = caps
        tr0 = np.where(train_df["capture_code"].to_numpy() == c0)[0]
        va0 = np.where(train_df["capture_code"].to_numpy() == c1)[0]
        splits.append(("LOCO_train0_val1", tr0, va0))
        splits.append(("LOCO_train1_val0", va0, tr0))
        strategy = "bidirectional_LOCO_by_capture"
    else:
        tr_idx, va_idx = [], []
        for c in caps:
            sub = train_df.index[train_df["capture_code"] == c].to_numpy()
            # Already sorted by window_id (chronological)
            cut = int(0.7 * len(sub))
            tr_idx.append(sub[:cut])
            va_idx.append(sub[cut:])
        splits.append(("CHRONO_70_30", np.concatenate(tr_idx), np.concatenate(va_idx)))
        strategy = "chronological_blocked_70_30"
    return strategy, splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--train-labels", required=True)
    ap.add_argument("--test-labels", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--source-label", default="hybrid_verified")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    (out_dir / "mlp_data").mkdir(exist_ok=True)

    # Assert zero leakage columns in feature definitions
    for fs_name, cols in FEATURE_SETS.items():
        overlap = set(cols) & LEAKAGE_FORBIDDEN
        assert not overlap, f"Leakage columns in {fs_name}: {overlap}"
        assert len(cols) == len(set(cols)), f"Duplicate feature in {fs_name}"

    print("=== Loading & aligning verified HPC features with ground truth ===")
    train_df = load_and_align(args.train_csv, args.train_labels, 0, 10355, 69944838)
    test_all_df = load_and_align(args.test_csv, args.test_labels, 1, 72170, 19487055)

    assert set(train_df["window_label"].unique()) == {0, 1}
    assert train_df["window_label"].value_counts().to_dict() == {1: 8594, 0: 1761}
    assert test_all_df["window_label"].value_counts().to_dict() == {0: 52083, -1: 18371, 1: 1716}

    # Save full compact ML-ready Parquet fingerprint datasets (preserving all 82,525 windows)
    train_df.to_parquet(out_dir / "train_2019_fingerprints.parquet", index=False)
    test_all_df.to_parquet(out_dir / "test_2018_fingerprints_all.parquet", index=False)

    test_elig_df = test_all_df[test_all_df["window_label"].isin([0, 1])].reset_index(drop=True)
    assert len(test_elig_df) == 53799
    test_elig_df.to_parquet(out_dir / "test_2018_fingerprints_eligible.parquet", index=False)

    # Also save dataset summary statistics JSON
    strategy, splits = make_internal_splits(train_df)
    print(f"Internal validation strategy: {strategy} ({len(splits)} fold(s))")

    y_train_all = train_df["window_label"].to_numpy(dtype=np.int64)
    y_test_all = test_elig_df["window_label"].to_numpy(dtype=np.int64)

    # Save feature schema documentation
    schema_info = {
        "source_label": args.source_label,
        "train_windows": int(len(train_df)),
        "train_benign": int((y_train_all == 0).sum()),
        "train_ddos": int((y_train_all == 1).sum()),
        "test_total_windows": int(len(test_all_df)),
        "test_eligible_windows": int(len(test_elig_df)),
        "test_benign": int((y_test_all == 0).sum()),
        "test_ddos": int((y_test_all == 1).sum()),
        "test_excluded_other_attack": int((test_all_df["window_label"] == -1).sum()),
        "excluded_byte_features": EXCLUDED_BYTE_FEATURES,
        "excluded_redundant_features": EXCLUDED_REDUNDANT_FEATURES,
        "feature_sets": FEATURE_SETS,
        "internal_validation_strategy": strategy,
        "folds": [
            {
                "name": name,
                "train_n": int(len(tr)),
                "val_n": int(len(va)),
                "train_pos": int(y_train_all[tr].sum()),
                "val_pos": int(y_train_all[va].sum()),
            }
            for name, tr, va in splits
        ],
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(schema_info, indent=2))

    # Export train-only-scaled .npz arrays for PyTorch MLP (CPU & GPU)
    for fs_name, cols in FEATURE_SETS.items():
        X_tr_raw = train_df[cols].to_numpy(dtype=np.float32)
        X_te_raw = test_elig_df[cols].to_numpy(dtype=np.float32)

        scaler_full = StandardScaler()
        X_tr_scaled = scaler_full.fit_transform(X_tr_raw).astype(np.float32)
        X_te_scaled = scaler_full.transform(X_te_raw).astype(np.float32)

        payload = {
            "X_train_full": X_tr_scaled,
            "y_train_full": y_train_all,
            "X_test_ext": X_te_scaled,
            "y_test_ext": y_test_all,
            "scaler_mean": scaler_full.mean_.astype(np.float64),
            "scaler_scale": scaler_full.scale_.astype(np.float64),
            "n_folds": np.array([len(splits)], dtype=np.int64),
        }
        for fi, (fname, tr, va) in enumerate(splits):
            sc = StandardScaler()
            payload[f"X_fold{fi}_tr"] = sc.fit_transform(X_tr_raw[tr]).astype(np.float32)
            payload[f"y_fold{fi}_tr"] = y_train_all[tr]
            payload[f"X_fold{fi}_va"] = sc.transform(X_tr_raw[va]).astype(np.float32)
            payload[f"y_fold{fi}_va"] = y_train_all[va]
            payload[f"fold{fi}_name"] = np.array([fname])
        np.savez_compressed(out_dir / "mlp_data" / f"{fs_name}.npz", **payload)

    # Train & evaluate Dummy baseline + Logistic Regression + Random Forest
    val_rows = []
    ext_rows = []
    ext_probs = {}
    val_oof_probs = {}

    # Dummy (majority-class) baseline for context
    dummy = DummyClassifier(strategy="most_frequent")
    dummy_val_metrics = []
    for fname, tr, va in splits:
        dummy.fit(np.zeros((len(tr), 1)), y_train_all[tr])
        p_va = dummy.predict_proba(np.zeros((len(va), 1)))[:, 1]
        m = compute_metrics(y_train_all[va], p_va)
        m.update({"model": "Dummy_Majority", "feature_set": "none", "fold": fname, "train_s": 0.0, "infer_s": 0.0})
        val_rows.append(m)
        dummy_val_metrics.append(m)

    dummy.fit(np.zeros((len(y_train_all), 1)), y_train_all)
    p_te_dummy = dummy.predict_proba(np.zeros((len(y_test_all), 1)))[:, 1]
    md = compute_metrics(y_test_all, p_te_dummy)
    md.update({"model": "Dummy_Majority", "feature_set": "none", "train_s": 0.0, "infer_s": 0.0, "n_features": 0})
    ext_rows.append(md)

    for fs_name, cols in FEATURE_SETS.items():
        X_tr_raw = train_df[cols].to_numpy(dtype=np.float64)
        X_te_raw = test_elig_df[cols].to_numpy(dtype=np.float64)

        for model_name in ["Logistic_Regression", "Random_Forest"]:
            oof_p = np.zeros(len(train_df), dtype=np.float64)
            oof_seen = np.zeros(len(train_df), dtype=bool)

            for fname, tr, va in splits:
                t0 = time.perf_counter()
                if model_name == "Logistic_Regression":
                    sc = StandardScaler()
                    Xtr = sc.fit_transform(X_tr_raw[tr])
                    Xva = sc.transform(X_tr_raw[va])
                    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
                    clf.fit(Xtr, y_train_all[tr])
                    t1 = time.perf_counter()
                    p_va = clf.predict_proba(Xva)[:, 1]
                    t2 = time.perf_counter()
                else:
                    clf = RandomForestClassifier(
                        n_estimators=200, max_depth=16, min_samples_leaf=2,
                        class_weight="balanced", n_jobs=4, random_state=SEED,
                    )
                    clf.fit(X_tr_raw[tr], y_train_all[tr])
                    t1 = time.perf_counter()
                    p_va = clf.predict_proba(X_tr_raw[va])[:, 1]
                    t2 = time.perf_counter()

                m = compute_metrics(y_train_all[va], p_va)
                m.update({
                    "model": model_name,
                    "feature_set": fs_name,
                    "fold": fname,
                    "n_features": len(cols),
                    "train_s": round(t1 - t0, 6),
                    "infer_s": round(t2 - t1, 6),
                })
                val_rows.append(m)
                oof_p[va] = p_va
                oof_seen[va] = True

            # Full refit on all eligible CIC-DDoS2019 training windows
            t0 = time.perf_counter()
            if model_name == "Logistic_Regression":
                scaler_full = StandardScaler()
                Xtr_f = scaler_full.fit_transform(X_tr_raw)
                Xte_f = scaler_full.transform(X_te_raw)
                clf_full = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
                clf_full.fit(Xtr_f, y_train_all)
                t1 = time.perf_counter()
                p_te = clf_full.predict_proba(Xte_f)[:, 1]
                t2 = time.perf_counter()
                artifact = {
                    "model_name": model_name,
                    "feature_set": fs_name,
                    "features": cols,
                    "scaler": scaler_full,
                    "model": clf_full,
                    "threshold": 0.5,
                    "seed": SEED,
                }
            else:
                clf_full = RandomForestClassifier(
                    n_estimators=200, max_depth=16, min_samples_leaf=2,
                    class_weight="balanced", n_jobs=4, random_state=SEED,
                )
                clf_full.fit(X_tr_raw, y_train_all)
                t1 = time.perf_counter()
                p_te = clf_full.predict_proba(X_te_raw)[:, 1]
                t2 = time.perf_counter()
                artifact = {
                    "model_name": model_name,
                    "feature_set": fs_name,
                    "features": cols,
                    "scaler": None,
                    "model": clf_full,
                    "threshold": 0.5,
                    "seed": SEED,
                }

            joblib.dump(artifact, out_dir / "models" / f"{model_name}__{fs_name}.joblib")

            me = compute_metrics(y_test_all, p_te)
            me.update({
                "model": model_name,
                "feature_set": fs_name,
                "n_features": len(cols),
                "train_s": round(t1 - t0, 6),
                "infer_s": round(t2 - t1, 6),
            })
            ext_rows.append(me)
            ext_probs[f"{model_name}__{fs_name}"] = p_te.astype(np.float32)
            if oof_seen.all():
                val_oof_probs[f"{model_name}__{fs_name}"] = oof_p.astype(np.float32)

    pd.DataFrame(val_rows).to_csv(out_dir / "ml_val_sklearn.csv", index=False)
    pd.DataFrame(ext_rows).to_csv(out_dir / "ml_ext_sklearn.csv", index=False)
    np.savez_compressed(out_dir / "sklearn_ext_probs.npz", **ext_probs)
    np.savez_compressed(out_dir / "sklearn_val_oof_probs.npz", **val_oof_probs)

    print("=== scikit-learn internal validation ===")
    print(pd.DataFrame(val_rows)[["model", "feature_set", "fold", "f1", "pr_auc_ap", "precision", "recall", "fpr"]].to_string(index=False))
    print("\n=== scikit-learn external test (NF-CSE-CIC-IDS2018-v3, untouched) ===")
    print(pd.DataFrame(ext_rows)[["model", "feature_set", "f1", "pr_auc_ap", "precision", "recall", "fpr", "tp", "fp", "tn", "fn"]].to_string(index=False))
    print("ML_SKLEARN_PIPELINE_PASSED")


if __name__ == "__main__":
    main()
