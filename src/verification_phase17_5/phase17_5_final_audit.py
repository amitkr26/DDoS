#!/usr/bin/env python3
"""Portable final reproducibility, integrity, and release audit script for DDoS HPC repository."""

import hashlib
import os
import pathlib
import re
import sys
import zipfile

sys.dont_write_bytecode = True

import docx

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

HISTORICAL_RESULTS_SHA256 = {
    "results/hpc_benchmarks_all_reps.csv": "4f53fa7f8a53f8e0ef29b257c387e6497c8df8ecd2777806d0533120b5e51928",
    "results/hpc_benchmarks_summary.csv": "bdb9cb5f5005b100d77637b7893e52202cb07404f05633a3dccd04a992227701",
    "results/ml/dashboard_test_predictions.parquet": "e14a9f137202b9be3a99f8b1c7719cc89a8e68a1793edb3fe96cbe236bfb6026",
    "results/ml/domain_shift_summary.csv": "c6fb808c98190b06f5a53f03570e3dcadac66954466a15ba37615da24909113c",
    "results/ml/feature_schema.json": "a133568f4f61ca683a9cc83a9b0897591ae04bc73cedbdd50b266f70c3826e16",
    "results/ml/gpu_device_info.json": "5f46e737a1434eacbda0c8ddbd296b772dabda120da18f5d502778523705a36a",
    "results/ml/ml_ext_mlp.csv": "e11ca080a55f40c3acef0461e9f98d477172cca2b2ff1b0adb4827dbc1fd0aa6",
    "results/ml/ml_ext_sklearn.csv": "73227f7ced6fe15b238340c697a93765a8ef0082fb4daf3ab05a1f29779c963e",
    "results/ml/ml_external_test_all.csv": "d39846246490d60a3b2f7560c99e46cb9893bc92c78e961c8be522155015a1b1",
    "results/ml/ml_internal_validation_all.csv": "435714e37c7199bef34fee2e5bf2f3af1e3f3e9a94cc5f98da7f3b5fef9fc745",
    "results/ml/ml_selection_ranking.csv": "7e6719705fb7b82472975491c3a2302b078bb360e8bd48366a44e2d51cf405b6",
    "results/ml/ml_val_mlp.csv": "2559511d17eece66cdd0739627e5cb6edcd3b84ff9f20da82f54b4f1e760d29d",
    "results/ml/ml_val_sklearn.csv": "7cb0cb9bf823d560a03f17b5a03e442da36cc3ff1fddf95275287a3b1d595b9d",
    "results/ml/mlp_gpu_benchmarks.csv": "1bde7a2b16fc5665d4e4275cb5f6a240922091d7f8a65e778824357780cb6743",
    "results/ml/models/Logistic_Regression__combined.joblib": "ae47483ab2e4b1f8b481626cd24409dda0d24f46bb5c8314e25ff5c6cfe459ab",
    "results/ml/models/Logistic_Regression__flow_only.joblib": "44df5b479bf7e04984222c70ba19103171dbafd690a029df32266d9f68fc6109",
    "results/ml/models/Logistic_Regression__graph_only.joblib": "2c65a24a56e52b98561cb9ba5c10b58b26ba44ca49d099c483daec07cbc48ef2",
    "results/ml/models/MLP_PyTorch__combined.pt": "768a50dbc2b10ff182df994702d8ae12f50ba2268ccd8814270fa04264eca356",
    "results/ml/models/MLP_PyTorch__flow_only.pt": "89107038a7b2b16676c775cba6f6f15f4fe7ad441e36b1f47d7bf846cd795bb2",
    "results/ml/models/MLP_PyTorch__graph_only.pt": "6015feec90de698af215ba3c1cb38dfc06667baff25499854d6e78b21d92d51a",
    "results/ml/models/Random_Forest__combined.joblib": "1c25b0c4b11658e011c3bf6a9ac0831279804b1510d8bf56d985ac3768d20a4d",
    "results/ml/selected_model_meta.json": "1b6fcb4a6969d53da79de27a20c7dc333032c837b742e389c287776f23921069",
    "results/ml/train_2019_fingerprints.parquet": "e20b68a377f08015c620a43f99a37c1d2f62e4c29da86dccdfaeefac659a3593",
    "results/pilot_graph_samples.json": "46e35baaaf0aee15e22310bb2e1f7503ed8ee123104bb1d26cc099cffb3fa76d",
    "results/plots/confusion_matrix_selected.png": "52798ed9b0c65e2ce62ba907055217d4d119de3cf2d58c82aea2b335101d15cb",
    "results/plots/gpu_vs_cpu_mlp.png": "60fb1139fcb622400514c9a6f4a38980eb7c729bc0731294daa9e3eadf42e6bf",
    "results/plots/hpc_efficiency.png": "2373d5989921d8b787fad363ba143d8c763d35319cf067b5a1e8d1e09ef02da7",
    "results/plots/hpc_speedup.png": "5346221ca3b08e73f25ba7b0ea658255101f3cbbf25cd14f22af2c7098addeea",
    "results/plots/hpc_throughput.png": "864d91a9410e8868a861499d3d8b28be8c1f36afe02d7c314131a0ce28d68107",
    "results/plots/hpc_wall_time.png": "0d17a153e05afa65ff1134e37e51017d68e0ab96a47c1e80b8e9067c0498f2c2",
    "results/plots/ml_detection_comparison.png": "e2cd242387d6504e6adc755364f57e342dd1aac1b88eabef0c3b45792a0ef4e9",
}

# Note: Commit 75e8b0e baseline app.py was a4d782943d1b08388e5cae0e0a7bc93f67d69df1d29111b378f01d4ea3464c7c;
# Commit 2629869 updated app.py to reference ml_detection_comparison_corrected.png, c775101 updated requirements.txt,
# and the 6-section presentation update revised app.py and src/verify_dashboard.py.
EXPECTED_SOURCES_AND_HARNESSES = {
    "src/feature_extractor_parallel.cpp": "f2c6fa75dcb2b429ee615a9adcb422c7b7c3034a208dd93bcdd190a3ed6c8cc5",
    "app.py": "6e3f96d57cdcbd74f4b45eed0db589806603e475bb2be249fcd06fb5264166b6",
    "requirements.txt": "80953f6b024b759ca561bdfe9541efba437f4d9f985517657a71fdbf1d1a8a3e",
    "src/verify_dashboard.py": "0b694db382cfc7652b6ae748acbcd54c23406089e62c4602b764f82041ccff7b",
    "src/regression_phase17_3/run_phase17_3.slurm": "e57557176fe0973bb369808197ea5acecb76d1298c665c87d8db63f78cd26964",
    "src/regression_phase17_3/phase17_3_suite.py": "5a4be93a02a7ae23de6203730ec5aff7ee5124364b13b06d5d721e380887057d",
    "src/verification_phase17_4/run_phase17_4.slurm": "513eb3d96f1a189781ae34ffede3cb8ad978b1bdf94864372fb33944a93ead37",
    "src/verification_phase17_4/phase17_4_verify.py": "4e7b5fe8b4654b447d320085e6c3c35a77c7447710355e8cdc59468e4d684c1c",
}

REQUIRED_DASHBOARD_RUNTIME_FILES = [
    "app.py",
    "requirements.txt",
    "results/pilot_graph_samples.json",
    "results/hpc_benchmarks_summary.csv",
    "results/ml/feature_schema.json",
    "results/ml/selected_model_meta.json",
    "results/ml/gpu_device_info.json",
    "results/ml/ml_selection_ranking.csv",
    "results/ml/ml_internal_validation_all.csv",
    "results/ml/ml_external_test_all.csv",
    "results/ml/domain_shift_summary.csv",
    "results/ml/mlp_gpu_benchmarks.csv",
    "results/ml/dashboard_test_predictions.parquet",
    "results/plots/hpc_wall_time.png",
    "results/plots/hpc_speedup.png",
    "results/plots/hpc_efficiency.png",
    "results/plots/hpc_throughput.png",
    "results/plots/ml_detection_comparison.png",
    "results/plots/ml_detection_comparison_corrected.png",
    "results/plots/confusion_matrix_selected.png",
    "results/plots/gpu_vs_cpu_mlp.png",
]


def sha256_bytes(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    # 1. Verify all 31 historical results hashes
    for rel, exp in HISTORICAL_RESULTS_SHA256.items():
        act = sha256_bytes(ROOT / rel)
        assert act == exp, f"Historical results mismatch: {rel} ({act} != {exp})"
    print(f"HISTORICAL_RESULTS_31: PASS ({len(HISTORICAL_RESULTS_SHA256)} files)")

    # 2. Verify corrected source & preserved Phase 17.3/17.4 harness hashes
    for rel, exp in EXPECTED_SOURCES_AND_HARNESSES.items():
        act = sha256_bytes(ROOT / rel)
        assert act == exp, f"Source/harness mismatch: {rel} ({act} != {exp})"
    print(f"SOURCES_AND_HARNESSES_8: PASS ({len(EXPECTED_SOURCES_AND_HARNESSES)} files)")

    # 3. Verify archived Phase 17.4 evidence SHA256SUMS.txt
    ev_dir = ROOT / "docs" / "evidence" / "phase17_4"
    ev_lines = (ev_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for ln in ev_lines:
        exp, rel = ln.split("  ", 1)
        act = sha256_bytes(ev_dir / rel)
        assert act == exp, f"Evidence mismatch: {rel} ({act} != {exp})"
    assert len(ev_lines) == 11, f"Expected 11 archived evidence files, found {len(ev_lines)}"
    print(f"ARCHIVED_EVIDENCE_11: PASS ({len(ev_lines)} files)")

    # 4. Verify required dashboard runtime file inventory
    missing_rt = [rel for rel in REQUIRED_DASHBOARD_RUNTIME_FILES if not (ROOT / rel).is_file()]
    assert not missing_rt, f"Missing dashboard runtime files: {missing_rt}"
    print(f"DASHBOARD_RUNTIME_INVENTORY: PASS ({len(REQUIRED_DASHBOARD_RUNTIME_FILES)} files)")

    # 5. Verify Streamlit 1.32.0 log expire_cache warning count
    st_log = (ev_dir / "artifacts" / "streamlit_132_verify.log").read_text(encoding="utf-8")
    expire_cnt = st_log.count("RuntimeWarning: coroutine 'expire_cache' was never awaited")
    assert expire_cnt == 16, f"Expected 16 expire_cache warnings, got {expire_cnt}"
    print(f"EXPIRE_CACHE_WARNINGS: PASS ({expire_cnt} occurrences)")

    # 6. Verify Markdown local links and referenced images
    md_docs = [
        ROOT / "README.md",
        ROOT / "FINAL_RESEARCH_REPORT.md",
        ROOT / "docs" / "PHASE_17_2_CORRECTION_PROVENANCE.md",
        ROOT / "docs" / "PHASE_17_3_REGRESSION_AUDIT.md",
        ROOT / "docs" / "PHASE_17_4_FINAL_VERIFICATION.md",
    ]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken_links = []
    checked_links = 0
    for mdp in md_docs:
        txt = mdp.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = target.split("#", 1)[0]
            resolved = (mdp.parent / target_no_anchor).resolve()
            checked_links += 1
            if not resolved.exists():
                broken_links.append((str(mdp.relative_to(ROOT)), target))
    assert not broken_links, f"Broken links found: {broken_links}"
    print(f"MARKDOWN_LINKS_AND_FIGURES: PASS ({checked_links} local links across {len(md_docs)} docs)")

    # 7. Final report Markdown & DOCX consistency verification
    md_txt = (ROOT / "FINAL_RESEARCH_REPORT.md").read_text(encoding="utf-8")
    doc = docx.Document(str(ROOT / "FINAL_RESEARCH_REPORT.docx"))
    docx_txt = "\n".join(
        [p.text for p in doc.paragraphs]
        + [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
    )
    for forbidden in ("5.014", "5.032", "zero exceptions", "D:\\HPC\\deliverables"):
        assert forbidden not in md_txt, f"Forbidden string {forbidden!r} in FINAL_RESEARCH_REPORT.md"
        assert forbidden not in docx_txt, f"Forbidden string {forbidden!r} in FINAL_RESEARCH_REPORT.docx"
    assert "`" not in docx_txt, "Raw backtick found in FINAL_RESEARCH_REPORT.docx"

    required_tokens = [
        "5.017180", "5.020031", "0.731649", "8.426811", "0.369494", "9.775257", "1.220488",
        "58.33×", "60.26×", "0.9004", "0.841417", "0.959476", "0.9233", "0.103695", "0.103701",
        "1.666605", "1.634125", "1.577", "2.591", "3,713", "21/22", "20/20",
        "13,728", "3,744", "484,191", "376,593", "eee24c2", "195725", "a6b781ef",
        "89,431,893", "82,525", "24", "Random Forest", "0.9706",
        "0.0661", "3.42%", "99.94%", "92.98%", "0.1037", "83.0%", "3.19%",
        "22.81×", "8.01×", "1.64×", "6.68×",
        "195738", "303722257", "107,598", "158", "expire_cache", "1.32.0",
    ]
    for tok in required_tokens:
        assert tok in md_txt, f"Missing {tok!r} in FINAL_RESEARCH_REPORT.md"
        assert tok in docx_txt, f"Missing {tok!r} in FINAL_RESEARCH_REPORT.docx"

    with zipfile.ZipFile(ROOT / "FINAL_RESEARCH_REPORT.docx") as zf:
        media = sorted(n for n in zf.namelist() if n.startswith("word/media/"))
        assert len(media) == 7, f"Expected 7 embedded images in DOCX, found {len(media)}"
        corr_hash = sha256_bytes(ROOT / "results/plots/ml_detection_comparison_corrected.png")
        media_hashes = {hashlib.sha256(zf.read(m)).hexdigest() for m in media}
        assert corr_hash in media_hashes, "Corrected ML plot not embedded in DOCX"
    print(f"REPORT_MD_DOCX_SYNC: PASS ({len(required_tokens)} tokens, {len(doc.tables)} tables, 7 embedded images)")

    # 8. Repository hygiene scan (excluding .git and Backup)
    caches, tmps, secret_files, secret_hits = [], [], [], []
    secret_ext = {".pem", ".ppk", ".key", ".p12", ".pfx"}
    secret_names = {"id_rsa", "id_ed25519", ".env", "credentials.json", "secrets.json"}
    token_re = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z\-_]{30,}|BEGIN [A-Z ]*PRIVATE KEY)")
    for dp, dns, fns in os.walk(ROOT):
        rel_d = pathlib.Path(dp).relative_to(ROOT)
        if rel_d.parts and rel_d.parts[0] in {".git", "Backup"}:
            dns[:] = []
            continue
        if "__pycache__" in dns:
            caches.append(str(rel_d / "__pycache__"))
        for fn in fns:
            fp = pathlib.Path(dp) / fn
            rel = str(fp.relative_to(ROOT)).replace("\\", "/")
            if fn.endswith((".pyc", ".pyo")):
                caches.append(rel)
            if fn.endswith((".tmp", ".bak", "~")):
                tmps.append(rel)
            if fp.suffix.lower() in secret_ext or fn.lower() in secret_names:
                secret_files.append(rel)
            if fp.suffix.lower() in {".py", ".cpp", ".md", ".slurm", ".sh", ".json", ".txt", ".log", ".out", ".err"} and fp.stat().st_size < 2 * 1024 * 1024:
                for idx, ln in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if token_re.search(ln):
                        secret_hits.append((rel, idx))

    assert not caches and not tmps and not secret_files and not secret_hits, (caches, tmps, secret_files, secret_hits)
    print("HYGIENE_SCAN: PASS (0 caches, 0 tmps, 0 secrets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
