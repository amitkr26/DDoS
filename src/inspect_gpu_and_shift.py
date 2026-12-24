import pandas as pd

g = pd.read_csv("/home/amitkumar/DDoS/results/ml/mlp_gpu_benchmarks.csv")
print("=== CPU vs A100 GPU TRAINING (median, 40 epochs, bs=256, n=10,355) ===")
tr = g[g["phase"] == "train"].groupby(["feature_set", "device"], as_index=False).agg(
    h2d_s=("h2d_s", "median"),
    compute_s=("compute_s", "median"),
    total_s=("total_s", "median"),
    mem_alloc_mib=("peak_mem_alloc_mib", "max"),
    mem_res_mib=("peak_mem_res_mib", "max"),
)
print(tr.to_string(index=False))

print("\n=== CPU vs A100 GPU INFERENCE (median, combined, n=53,799) ===")
inf = g[(g["phase"] == "inference") & (g["feature_set"] == "combined")].groupby(
    ["batch_size", "device"], as_index=False
).agg(
    h2d_s=("h2d_s", "median"),
    compute_s=("compute_s", "median"),
    d2h_s=("d2h_s", "median"),
    total_s=("total_s", "median"),
    samples_per_sec=("samples_per_sec", "median"),
)
print(inf.to_string(index=False))

print("\n=== TRAIN vs EXTERNAL TEST FEATURE DISTRIBUTION SHIFT (medians) ===")
tr_df = pd.read_parquet("/home/amitkumar/DDoS/results/ml/train_2019_fingerprints.parquet")
te_df = pd.read_parquet("/home/amitkumar/DDoS/results/ml/test_2018_fingerprints_eligible.parquet")
cols = [
    "flow_count", "total_packets", "mean_packets", "mean_duration_ms",
    "node_count", "edge_count", "density", "mean_in_degree",
    "source_entropy", "destination_entropy", "source_concentration", "destination_concentration",
]
rows = []
for c in cols:
    rows.append({
        "feature": c,
        "tr_benign_med": round(float(tr_df.loc[tr_df.window_label == 0, c].median()), 3),
        "tr_ddos_med": round(float(tr_df.loc[tr_df.window_label == 1, c].median()), 3),
        "te_benign_med": round(float(te_df.loc[te_df.window_label == 0, c].median()), 3),
        "te_ddos_med": round(float(te_df.loc[te_df.window_label == 1, c].median()), 3),
    })
ds = pd.DataFrame(rows)
print(ds.to_string(index=False))
ds.to_csv("/home/amitkumar/DDoS/results/ml/domain_shift_summary.csv", index=False)
