#!/usr/bin/env python3
"""Phase 17.4 Remote Verification Runner (CPU SLURM job, read-only toward historical results)."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import streamlit

ROOT = Path("/home/amitkumar/DDoS")
VER_DIR = ROOT / "phase17_4_verification"
WORKSPACE = VER_DIR / "workspace"
ARTIFACTS = VER_DIR / "artifacts"
PYTHON_BIN = "/home/apps/anaconda3/bin/python"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_streamlit_verification() -> dict:
    app_path = WORKSPACE / "app.py"
    verify_script = WORKSPACE / "src" / "verify_dashboard.py"
    results_link = WORKSPACE / "results"

    info = {
        "streamlit_version": str(streamlit.__version__),
        "is_expected_1_32_0": str(streamlit.__version__) == "1.32.0",
        "app_py_sha256": sha256_file(app_path) if app_path.exists() else None,
        "verify_dashboard_sha256": sha256_file(verify_script) if verify_script.exists() else None,
        "results_symlink_target": os.path.realpath(results_link) if results_link.exists() else None,
        "verify_dashboard_returncode": None,
        "verify_dashboard_passed": False,
        "stdout": "",
        "stderr": "",
        "harness_fallback_probe": None,
    }

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [PYTHON_BIN, "-B", str(verify_script)],
        cwd=str(WORKSPACE),
        env=env,
        capture_output=True,
        text=True,
    )
    info["verify_dashboard_returncode"] = int(proc.returncode)
    info["stdout"] = proc.stdout
    info["stderr"] = proc.stderr
    info["verify_dashboard_passed"] = (
        proc.returncode == 0 and "STREAMLIT_APPTEST_ALL_PAGES_PASSED" in proc.stdout
    )

    log_path = ARTIFACTS / "streamlit_132_verify.log"
    log_path.write_text(
        f"returncode={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )

    # If the 1.68-authored verify_dashboard script hits a harness API difference under 1.32.0,
    # separately probe app.py page rendering and False Negatives with Streamlit 1.32.0 AppTest
    # so harness incompatibility is distinguished cleanly from application defects.
    if not info["verify_dashboard_passed"]:
        from streamlit.testing.v1 import AppTest

        probe_results = []
        try:
            at = AppTest.from_file(str(app_path), default_timeout=30)
            at.run()
            probe_results.append({
                "step": "Project Overview",
                "exceptions": [str(e.value) for e in at.exception],
            })
            for page in [
                "Dataset & Graph Characteristics",
                "ML Detection & Selected Model",
                "Window Inspector",
                "HPC & GPU Benchmarks",
            ]:
                at.sidebar.radio[0].set_value(page).run()
                entry = {
                    "step": page,
                    "exceptions": [str(e.value) for e in at.exception],
                }
                if page == "Window Inspector":
                    at.selectbox[0].set_value("False Negatives").run()
                    entry["false_negatives_exceptions"] = [str(e.value) for e in at.exception]
                probe_results.append(entry)
            info["harness_fallback_probe"] = {"status": "completed", "pages": probe_results}
        except Exception as exc:
            info["harness_fallback_probe"] = {"status": "probe_error", "error": repr(exc), "pages": probe_results}

    return info


def run_rf_remaining_verification() -> dict:
    ml_dir = ROOT / "results" / "ml"
    schema = json.loads((ml_dir / "feature_schema.json").read_text(encoding="utf-8"))
    preds = pd.read_parquet(ml_dir / "dashboard_test_predictions.parquet")
    ext_csv = pd.read_csv(ml_dir / "ml_external_test_all.csv")

    y_true = preds["window_label"].to_numpy(dtype=np.int64)
    n_rows = int(len(preds))
    targets = [
        ("flow_only", "Random_Forest__flow_only.joblib", "prob__Random_Forest__flow_only"),
        ("graph_only", "Random_Forest__graph_only.joblib", "prob__Random_Forest__graph_only"),
    ]

    results = {
        "n_eligible_test_windows": n_rows,
        "total_window_comparisons": n_rows * len(targets),
        "checkpoints": {},
    }

    for fs_name, ckpt_name, parquet_col in targets:
        ckpt_path = ml_dir / "models" / ckpt_name
        ckpt_sha = sha256_file(ckpt_path)
        ckpt_bytes = int(ckpt_path.stat().st_size)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            artifact = joblib.load(ckpt_path)
        warning_msgs = [f"{w.category.__name__}: {w.message}" for w in caught]

        expected_features = list(schema["feature_sets"][fs_name])
        ckpt_features = list(artifact["features"])
        features_exact_match = ckpt_features == expected_features

        X = preds[ckpt_features].to_numpy(dtype=np.float64)
        clf = artifact["model"]
        p_f64 = clf.predict_proba(X)[:, 1].astype(np.float64)
        p_saved = preds[parquet_col].to_numpy(dtype=np.float64)

        max_abs_diff = float(np.max(np.abs(p_f64 - p_saved)))
        mean_abs_diff = float(np.mean(np.abs(p_f64 - p_saved)))
        f32_roundtrip = p_f64.astype(np.float32).astype(np.float64)
        max_abs_diff_f32_roundtrip = float(np.max(np.abs(f32_roundtrip - p_saved)))
        class_mismatches = int(np.sum((p_f64 >= 0.50) != (p_saved >= 0.50)))

        y_pred = (p_f64 >= 0.50).astype(np.int64)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        fpr = float(fp / (fp + tn))
        ap_f64 = float(average_precision_score(y_true, p_f64))
        ap_saved_f32 = float(average_precision_score(y_true, p_saved))

        csv_match = ext_csv[(ext_csv["model"] == "Random_Forest") & (ext_csv["feature_set"] == fs_name)]
        csv_row = csv_match.iloc[0].to_dict() if len(csv_match) == 1 else {}

        results["checkpoints"][ckpt_name] = {
            "path": str(ckpt_path),
            "bytes": ckpt_bytes,
            "sha256": ckpt_sha,
            "load_warnings": warning_msgs,
            "model_name": artifact.get("model_name"),
            "feature_set": artifact.get("feature_set"),
            "n_features_schema": len(expected_features),
            "n_features_checkpoint": len(ckpt_features),
            "features_exact_match": features_exact_match,
            "features": ckpt_features,
            "scaler_is_none": artifact.get("scaler") is None,
            "threshold_saved": artifact.get("threshold"),
            "seed_saved": artifact.get("seed"),
            "estimator_type": type(clf).__name__,
            "estimator_params": {
                "n_estimators": getattr(clf, "n_estimators", None),
                "max_depth": getattr(clf, "max_depth", None),
                "min_samples_leaf": getattr(clf, "min_samples_leaf", None),
                "class_weight": getattr(clf, "class_weight", None),
                "random_state": getattr(clf, "random_state", None),
                "n_features_in_": int(getattr(clf, "n_features_in_", -1)),
            },
            "comparison_vs_saved_parquet": {
                "parquet_column": parquet_col,
                "max_abs_diff_f64_vs_saved_f32": max_abs_diff,
                "mean_abs_diff_f64_vs_saved_f32": mean_abs_diff,
                "max_abs_diff_f32_roundtrip_vs_saved": max_abs_diff_f32_roundtrip,
                "class_mismatches_at_0_50": class_mismatches,
            },
            "recomputed_metrics_f64_at_0_50": {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "fpr": fpr,
                "average_precision_f64": ap_f64,
                "average_precision_saved_f32": ap_saved_f32,
            },
            "stored_csv_metrics": {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in csv_row.items()},
        }

    (ARTIFACTS / "rf_remaining_verification.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def run_phase17_3_audit() -> dict:
    reg_dir = ROOT / "phase17_3_regression"
    files_to_hash = [
        "feature_extractor_parallel.cpp",
        "bin/feature_extractor_omp",
        "bin/feature_extractor_hybrid",
        "phase17_3_suite.py",
        "run_phase17_3.slurm",
        "logs/p17_3_195725.out",
        "logs/p17_3_195725.err",
        "compile_omp.log",
        "compile_hybrid.log",
        "pre_manifest.sha256",
    ]
    hashes = {}
    for rel in files_to_hash:
        p = reg_dir / rel
        hashes[rel] = {
            "exists": p.exists(),
            "bytes": int(p.stat().st_size) if p.exists() else None,
            "sha256": sha256_file(p) if p.exists() else None,
        }

    logs_out_dir = ARTIFACTS / "phase17_3_logs"
    logs_out_dir.mkdir(parents=True, exist_ok=True)
    for rel in [
        "logs/p17_3_195725.out",
        "logs/p17_3_195725.err",
        "compile_omp.log",
        "compile_hybrid.log",
    ]:
        src_p = reg_dir / rel
        if src_p.exists():
            shutil.copy2(src_p, logs_out_dir / src_p.name)

    suite_summary = reg_dir / "outputs" / "suite_summary.json"
    if suite_summary.exists() and suite_summary.stat().st_size <= 512 * 1024:
        shutil.copy2(suite_summary, logs_out_dir / "suite_summary.json")

    manifest_proc = subprocess.run(
        ["sha256sum", "-c", "phase17_3_regression/pre_manifest.sha256"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    ok_lines = [ln for ln in manifest_proc.stdout.splitlines() if ln.endswith(": OK")]
    fail_lines = [ln for ln in manifest_proc.stdout.splitlines() if not ln.endswith(": OK") and ln.strip()]
    (ARTIFACTS / "pre_manifest_158_check.txt").write_text(
        f"returncode={manifest_proc.returncode}\n"
        f"ok_count={len(ok_lines)}\n"
        f"non_ok_count={len(fail_lines)}\n"
        f"--- NON-OK STDOUT ---\n" + "\n".join(fail_lines) + "\n"
        f"--- STDERR ---\n{manifest_proc.stderr}\n",
        encoding="utf-8",
    )

    return {
        "phase17_3_hashes": hashes,
        "pre_manifest_158_returncode": int(manifest_proc.returncode),
        "pre_manifest_158_ok_count": len(ok_lines),
        "pre_manifest_158_fail_lines": fail_lines,
        "pre_manifest_158_stderr": manifest_proc.stderr,
        "suite_summary_copied": suite_summary.exists(),
    }


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    env_info = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "packages": {
            "streamlit": str(streamlit.__version__),
            "pandas": str(pd.__version__),
            "pyarrow": str(pyarrow.__version__),
            "numpy": str(np.__version__),
            "scikit_learn": str(sklearn.__version__),
            "joblib": str(joblib.__version__),
            "matplotlib": str(matplotlib.__version__),
        },
    }

    st_res = run_streamlit_verification()
    rf_res = run_rf_remaining_verification()
    p173_res = run_phase17_3_audit()

    summary = {
        "environment": env_info,
        "task_a_streamlit_1_32_0": {k: v for k, v in st_res.items() if k not in {"stdout", "stderr"}},
        "task_b_rf_remaining_checkpoints": rf_res,
        "task_c_phase17_3_audit": p173_res,
    }
    (ARTIFACTS / "phase17_4_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("=== TASK A: Streamlit 1.32.0 Verification ===")
    print(f"Streamlit version: {st_res['streamlit_version']} (expected 1.32.0: {st_res['is_expected_1_32_0']})")
    print(f"verify_dashboard returncode: {st_res['verify_dashboard_returncode']}")
    print(f"verify_dashboard passed: {st_res['verify_dashboard_passed']}")
    if st_res["harness_fallback_probe"] is not None:
        print("Harness fallback probe:", json.dumps(st_res["harness_fallback_probe"], indent=2))

    print("\n=== TASK B: Remaining RF Checkpoint Verification ===")
    for name, c in rf_res["checkpoints"].items():
        cmp_d = c["comparison_vs_saved_parquet"]
        met_d = c["recomputed_metrics_f64_at_0_50"]
        print(
            f"{name}: sha256={c['sha256']} warnings={len(c['load_warnings'])} "
            f"features_match={c['features_exact_match']} "
            f"max_f64_vs_f32={cmp_d['max_abs_diff_f64_vs_saved_f32']:.3e} "
            f"f32_roundtrip_diff={cmp_d['max_abs_diff_f32_roundtrip_vs_saved']:.3e} "
            f"class_mismatches={cmp_d['class_mismatches_at_0_50']} "
            f"TP={met_d['tp']} FP={met_d['fp']} TN={met_d['tn']} FN={met_d['fn']} "
            f"Acc={met_d['accuracy']:.6f} Prec={met_d['precision']:.6f} "
            f"Rec={met_d['recall']:.6f} F1={met_d['f1']:.6f} "
            f"FPR={met_d['fpr']:.6f} AP_f64={met_d['average_precision_f64']:.6f}"
        )

    print("\n=== TASK C: Phase 17.3 Hashes & 158-File Manifest ===")
    print(
        f"pre_manifest.sha256 check: returncode={p173_res['pre_manifest_158_returncode']} "
        f"ok={p173_res['pre_manifest_158_ok_count']} fail={len(p173_res['pre_manifest_158_fail_lines'])}"
    )
    for rel, hinfo in p173_res["phase17_3_hashes"].items():
        print(f"  {rel}: exists={hinfo['exists']} bytes={hinfo['bytes']} sha256={hinfo['sha256']}")

    ok_all = (
        st_res["is_expected_1_32_0"]
        and st_res["verify_dashboard_passed"]
        and p173_res["pre_manifest_158_returncode"] == 0
        and p173_res["pre_manifest_158_ok_count"] == 158
        and all(
            c["features_exact_match"]
            and c["comparison_vs_saved_parquet"]["class_mismatches_at_0_50"] == 0
            for c in rf_res["checkpoints"].values()
        )
    )
    print(f"\nPHASE_17_4_REMOTE_OVERALL_OK={ok_all}")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
