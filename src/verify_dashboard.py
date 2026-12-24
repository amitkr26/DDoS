#!/usr/bin/env python3
"""Portable automated verification suite for the Streamlit dashboard (app.py)."""
import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = ROOT / "app.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest


class WidthWarningCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        msg = record.getMessage()
        if "use_container_width" in msg or "use_column_width" in msg:
            self.messages.append(msg)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _all_text(at):
    chunks = []
    for col in (at.markdown, at.caption, at.info, at.warning, at.text, at.subheader, at.title):
        for el in col:
            chunks.append(str(getattr(el, "value", "")))
    return "\n".join(chunks)


def main():
    check(APP_PATH.is_file(), f"Missing dashboard entry point: {APP_PATH}")
    schema = json.loads((ROOT / "results/ml/feature_schema.json").read_text(encoding="utf-8"))
    preds = pd.read_parquet(ROOT / "results/ml/dashboard_test_predictions.parquet")
    expected_first_wid = str(int(preds.iloc[0]["window_id"]))
    expected_last_wid = str(int(preds.iloc[-1]["window_id"]))
    check(expected_last_wid == "304004213", f"Expected last window_id 304004213, got {expected_last_wid}")
    combined_feats = schema["feature_sets"]["combined"]

    st_logger = logging.getLogger("streamlit")
    warn_cap = WidthWarningCapture()
    st_logger.addHandler(warn_cap)

    results = []

    def run_test(name, fn):
        try:
            fn()
            results.append((name, "PASS", ""))
            print(f"[PASS] {name}")
        except Exception as exc:
            results.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)

    def t01_initial_overview():
        at.run()
        check(not at.exception, f"Exceptions on initial load: {[e.value for e in at.exception]}")
        metrics = [m.value for m in at.metric]
        check(metrics[:3] == ["89,431,893", "82,525", "64,154"], f"Unexpected overview metrics: {metrics}")
        txt = _all_text(at)
        check("Offline/replay-based" in txt, "Missing offline/replay provenance wording")
        check("not operationally suitable" in txt, "Missing external suitability warning on overview")

    def t02_repeat_rerun():
        at.run()
        check(not at.exception, f"Exceptions on repeat rerun: {[e.value for e in at.exception]}")
        check(len(at.dataframe) == 1, f"Expected 1 overview table, got {len(at.dataframe)}")

    def t03_dataset_graph_page():
        at.sidebar.radio[0].set_value("Dataset & Graph Characteristics").run()
        check(not at.exception, f"Exceptions on page 2: {[e.value for e in at.exception]}")
        check(len(at.selectbox) >= 1, "Feature selector missing on page 2")

    def t04_feature_selections():
        for idx in (0, len(combined_feats) // 2, len(combined_feats) - 1):
            at.selectbox[0].set_value(combined_feats[idx]).run()
            check(not at.exception, f"Exception on feature {combined_feats[idx]}: {[e.value for e in at.exception]}")

    def t05_ml_detection_page():
        at.sidebar.radio[0].set_value("ML Detection & Selected Model").run()
        check(not at.exception, f"Exceptions on page 3: {[e.value for e in at.exception]}")
        check(len(at.dataframe) == 2, f"Expected 2 ML tables, got {len(at.dataframe)}")

    def t20_dummy_and_external_context():
        txt = _all_text(at)
        for token in ("Dummy_Majority", "0.841417", "0.959476", "0.9004", "0.9233", "Average Precision (AP)", "92.98%", "0.0661"):
            check(token in txt, f"Missing scientific context token on ML page: {token}")

    def t06_window_inspector_all():
        at.sidebar.radio[0].set_value("Window Inspector").run()
        check(not at.exception, f"Exceptions on Window Inspector: {[e.value for e in at.exception]}")
        txt = _all_text(at)
        check("53,799" in txt, "Expected 53,799 matching eligible windows")
        check("precomputed saved probabilities" in txt, "Missing saved-prediction provenance caption")

    def t07_first_eligible_window():
        check(at.metric[0].value == expected_first_wid, f"Expected first window {expected_first_wid}, got {at.metric[0].value}")

    def t08_last_eligible_window():
        check(len(at.number_input) == 1, "Expected number_input window selector")
        at.number_input[0].set_value(len(preds) - 1).run()
        check(not at.exception, f"Exception at index 53798: {[e.value for e in at.exception]}")
        check(at.metric[0].value == "304004213", f"Expected window_id 304004213 at index 53798, got {at.metric[0].value}")

    def t09_filter_true_ddos():
        at.selectbox[0].set_value("True DDoS (1)").run()
        check(not at.exception, f"Exception on True DDoS: {[e.value for e in at.exception]}")
        check("1,716" in _all_text(at), "Expected 1,716 True DDoS matches")

    def t10_filter_true_benign():
        at.selectbox[0].set_value("True Benign (0)").run()
        check(not at.exception, f"Exception on True Benign: {[e.value for e in at.exception]}")
        check("52,083" in _all_text(at), "Expected 52,083 True Benign matches")

    def t11_filter_false_positives():
        at.selectbox[0].set_value("False Positives").run()
        check(not at.exception, f"Exception on False Positives: {[e.value for e in at.exception]}")
        check("48,426" in _all_text(at), "Expected 48,426 False Positives")

    def t12_filter_false_negatives():
        at.selectbox[0].set_value("False Negatives").run()
        check(not at.exception, f"Exception on False Negatives: {[e.value for e in at.exception]}")
        check("1**" in _all_text(at) or "Matching windows: **1**" in _all_text(at), "Expected 1 False Negative match")

    def t14_single_row_selection():
        check(len(at.number_input) == 0 and len(at.slider) == 0, "Single-row view should not render range slider or number_input")
        check("Showing the single matching window" in _all_text(at), "Missing single-row caption")

    def t13_filter_true_positives():
        at.selectbox[0].set_value("True Positives").run()
        check(not at.exception, f"Exception on True Positives: {[e.value for e in at.exception]}")
        check("1,715" in _all_text(at), "Expected 1,715 True Positives")

    def t16_high_index_filter_switch():
        at.selectbox[0].set_value("All eligible").run()
        check(not at.exception, f"Exception returning to All eligible: {[e.value for e in at.exception]}")
        at.number_input[0].set_value(50000).run()
        check(not at.exception, f"Exception setting index 50000: {[e.value for e in at.exception]}")
        at.selectbox[0].set_value("True DDoS (1)").run()
        check(not at.exception, f"Exception switching from index 50000 to True DDoS: {[e.value for e in at.exception]}")
        check(at.number_input[0].value == 0, f"Expected reset index 0 on switched filter, got {at.number_input[0].value}")

    def t17_hpc_gpu_page():
        at.sidebar.radio[0].set_value("HPC & GPU Benchmarks").run()
        check(not at.exception, f"Exception on HPC & GPU Benchmarks: {[e.value for e in at.exception]}")
        check(len(at.dataframe) == 2, f"Expected 2 benchmark tables, got {len(at.dataframe)}")
        txt = _all_text(at)
        check("not full-pipeline acceleration" in txt, "Missing compute vs full-pipeline warning")
        check("Unavailable" in txt, "Missing MPI RSS unavailability note")

    def t18_cycle_back_overview():
        at.sidebar.radio[0].set_value("Project Overview").run()
        check(not at.exception, f"Exception cycling back to overview: {[e.value for e in at.exception]}")

    app_source = APP_PATH.read_text(encoding="utf-8")

    def t15_empty_result_handling():
        empty_code = app_source.replace(
            "df = test_preds.copy()", "df = test_preds.iloc[0:0].copy()"
        ).replace("Path(__file__).resolve().parent", f"Path({str(ROOT)!r})")
        at_e = AppTest.from_string(empty_code, default_timeout=25)
        at_e.run()
        at_e.sidebar.radio[0].set_value("Window Inspector").run()
        check(not at_e.exception, f"Exception on empty-filter test: {[e.value for e in at_e.exception]}")
        check("No eligible external test windows match" in _all_text(at_e), "Missing empty-result message")

    def t19_missing_file_fallback():
        missing_dir = ROOT / "__nonexistent_audit_dir__"
        missing_code = app_source.replace("Path(__file__).resolve().parent", f"Path({str(missing_dir)!r})")
        at_m = AppTest.from_string(missing_code, default_timeout=20)
        at_m.run()
        check(not at_m.exception, f"Exception on missing files initial load: {[e.value for e in at_m.exception]}")
        for opt in at_m.sidebar.radio[0].options[1:]:
            at_m.sidebar.radio[0].set_value(opt).run()
            check(not at_m.exception, f"Exception on missing files page {opt}: {[e.value for e in at_m.exception]}")

    tests = [
        ("01_initial_project_overview", t01_initial_overview),
        ("02_repeat_rerun", t02_repeat_rerun),
        ("03_dataset_and_graph_characteristics", t03_dataset_graph_page),
        ("04_first_middle_last_feature_selection", t04_feature_selections),
        ("05_ml_detection_page", t05_ml_detection_page),
        ("20_dummy_and_external_failure_context", t20_dummy_and_external_context),
        ("06_window_inspector_all_eligible", t06_window_inspector_all),
        ("07_first_eligible_window", t07_first_eligible_window),
        ("08_last_eligible_window_304004213", t08_last_eligible_window),
        ("09_true_ddos_filter", t09_filter_true_ddos),
        ("10_true_benign_filter", t10_filter_true_benign),
        ("11_false_positives_filter", t11_filter_false_positives),
        ("12_false_negatives_filter", t12_filter_false_negatives),
        ("14_single_row_selection", t14_single_row_selection),
        ("13_true_positives_filter", t13_filter_true_positives),
        ("16_high_index_filter_switch", t16_high_index_filter_switch),
        ("17_hpc_and_gpu_benchmarks", t17_hpc_gpu_page),
        ("18_navigation_back_to_overview", t18_cycle_back_overview),
        ("15_empty_result_handling", t15_empty_result_handling),
        ("19_missing_file_fallback_all_pages", t19_missing_file_fallback),
    ]

    for tname, tfn in tests:
        run_test(tname, tfn)

    st_logger.removeHandler(warn_cap)
    major_minor = tuple(int(x) for x in st.__version__.split(".")[:2])
    if major_minor >= (1, 50) and warn_cap.messages:
        results.append(("obsolete_width_warnings", "FAIL", f"{len(warn_cap.messages)} width warnings logged"))
        print(f"[FAIL] obsolete_width_warnings: {warn_cap.messages[:3]}", file=sys.stderr)
    else:
        print(f"[PASS] zero_obsolete_width_warnings (Streamlit {st.__version__}, captured={len(warn_cap.messages)})")

    passed = sum(1 for _, status, _ in results if status == "PASS")
    failed = sum(1 for _, status, _ in results if status == "FAIL")
    print(f"\nSUMMARY: {passed} PASSED, {failed} FAILED out of {len(results)} checks")
    if failed:
        sys.exit(1)
    print("STREAMLIT_APPTEST_ALL_PAGES_PASSED")


if __name__ == "__main__":
    main()
