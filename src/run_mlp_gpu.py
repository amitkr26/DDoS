#!/usr/bin/env python3
"""Phase 12 (part 2) & Phase 13: PyTorch MLP training, internal validation,
untouched external testing, and controlled CPU vs A100 GPU benchmarking.
Runs inside /home/apps1/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python (numpy + torch only).
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
EPOCHS = 40
BATCH_SIZE = 256
LR = 1e-3
FEATURE_SETS = ["flow_only", "graph_only", "combined"]


class SimpleMLP(nn.Module):
    """Small, beginner-friendly 2-hidden-layer MLP for binary DDoS detection."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics_np(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Exact average precision (matches sklearn.metrics.average_precision_score)
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true):
        ap = float("nan")
    else:
        order = np.argsort(-y_prob, kind="mergesort")
        y_sorted = y_true[order]
        distinct = np.where(np.diff(y_prob[order]))[0]
        thresh_idx = np.r_[distinct, y_true.size - 1]
        tps = np.cumsum(y_sorted)[thresh_idx]
        fps = 1 + thresh_idx - tps
        prec_curve = tps / (tps + fps)
        rec_curve = tps / n_pos
        rec_prev = np.r_[0.0, rec_curve[:-1]]
        ap = float(np.sum((rec_curve - rec_prev) * prec_curve))

    return {
        "accuracy": float(acc), "precision": float(prec), "recall": float(rec),
        "f1": float(f1), "fpr": float(fpr), "pr_auc_ap": ap,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "threshold": float(threshold),
    }


def train_mlp_timed(X_np, y_np, device, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, seed=SEED):
    """Train SimpleMLP with separated H2D transfer, compute, and total timing."""
    set_seed(seed)
    in_dim = X_np.shape[1]
    pos = float((y_np == 1).sum())
    neg = float((y_np == 0).sum())
    pos_weight_val = neg / max(pos, 1.0)

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_total_start = time.perf_counter()

    model = SimpleMLP(in_dim).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Pre-load full dataset tensor once to measure clean H2D transfer separately
    t_h2d_start = time.perf_counter()
    X_t = torch.from_numpy(X_np).to(device)
    y_t = torch.from_numpy(y_np.astype(np.float32)).to(device)
    if is_cuda:
        torch.cuda.synchronize(device)
    h2d_s = time.perf_counter() - t_h2d_start

    n = X_t.shape[0]
    t_comp_start = time.perf_counter()
    model.train()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx]
            yb = y_t[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
    if is_cuda:
        torch.cuda.synchronize(device)
    compute_s = time.perf_counter() - t_comp_start
    total_s = time.perf_counter() - t_total_start

    peak_alloc = int(torch.cuda.max_memory_allocated(device)) if is_cuda else 0
    peak_res = int(torch.cuda.max_memory_reserved(device)) if is_cuda else 0

    return model, {
        "h2d_s": h2d_s,
        "compute_s": compute_s,
        "d2h_s": 0.0,
        "total_s": total_s,
        "peak_mem_alloc_bytes": peak_alloc,
        "peak_mem_res_bytes": peak_res,
    }


def infer_mlp_timed(model, X_np, device, batch_size=1024):
    """Run batched inference with separated H2D, compute, and D2H timing."""
    is_cuda = device.type == "cuda"
    model.eval()

    if is_cuda:
        torch.cuda.synchronize(device)
    t_total_start = time.perf_counter()

    h2d_s = 0.0
    compute_s = 0.0
    d2h_s = 0.0
    chunks = []

    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            xb_cpu = torch.from_numpy(X_np[i : i + batch_size])

            t0 = time.perf_counter()
            xb = xb_cpu.to(device)
            if is_cuda:
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            probs_dev = torch.sigmoid(model(xb))
            if is_cuda:
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()

            probs_cpu = probs_dev.cpu().numpy()
            t3 = time.perf_counter()

            h2d_s += t1 - t0
            compute_s += t2 - t1
            d2h_s += t3 - t2
            chunks.append(probs_cpu)

    total_s = time.perf_counter() - t_total_start
    return np.concatenate(chunks), {
        "h2d_s": h2d_s,
        "compute_s": compute_s,
        "d2h_s": d2h_s,
        "total_s": total_s,
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    mlp_dir = data_dir / "mlp_data"
    models_dir = data_dir / "models"
    models_dir.mkdir(exist_ok=True)

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "unavailable"
    gpu_cap = list(torch.cuda.get_device_capability(0)) if has_cuda else []
    print(f"PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda} | CUDA available: {has_cuda} | Device: {gpu_name}")

    device_info = {
        "torch_version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": has_cuda,
        "gpu_name": gpu_name,
        "gpu_capability": gpu_cap,
        "cpu_threads_torch": torch.get_num_threads(),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "seed": SEED,
        "architecture": "Linear(in,64)-ReLU-Dropout(0.1)-Linear(64,32)-ReLU-Linear(32,1)",
    }
    (data_dir / "gpu_device_info.json").write_text(json.dumps(device_info, indent=2))

    # Primary training/evaluation device (GPU if available, else CPU)
    eval_device = torch.device("cuda:0" if has_cuda else "cpu")

    val_rows = []
    ext_rows = []
    ext_probs = {}
    bench_rows = []

    for fs_name in FEATURE_SETS:
        z = np.load(mlp_dir / f"{fs_name}.npz", allow_pickle=False)
        X_full = z["X_train_full"]
        y_full = z["y_train_full"]
        X_ext = z["X_test_ext"]
        y_ext = z["y_test_ext"]
        n_folds = int(z["n_folds"][0])

        # Internal validation folds
        for fi in range(n_folds):
            fname = str(z[f"fold{fi}_name"][0])
            Xtr, ytr = z[f"X_fold{fi}_tr"], z[f"y_fold{fi}_tr"]
            Xva, yva = z[f"X_fold{fi}_va"], z[f"y_fold{fi}_va"]
            model, tr_t = train_mlp_timed(Xtr, ytr, eval_device)
            p_va, inf_t = infer_mlp_timed(model, Xva, eval_device, batch_size=1024)
            m = compute_metrics_np(yva, p_va)
            m.update({
                "model": "MLP_PyTorch",
                "feature_set": fs_name,
                "fold": fname,
                "n_features": int(X_full.shape[1]),
                "device": str(eval_device),
                "train_s": round(tr_t["total_s"], 6),
                "infer_s": round(inf_t["total_s"], 6),
            })
            val_rows.append(m)

        # Full refit on all 10,355 eligible training windows
        model_full, tr_t = train_mlp_timed(X_full, y_full, eval_device)
        p_ext, inf_t = infer_mlp_timed(model_full, X_ext, eval_device, batch_size=1024)
        me = compute_metrics_np(y_ext, p_ext)
        me.update({
            "model": "MLP_PyTorch",
            "feature_set": fs_name,
            "n_features": int(X_full.shape[1]),
            "device": str(eval_device),
            "train_s": round(tr_t["total_s"], 6),
            "infer_s": round(inf_t["total_s"], 6),
        })
        ext_rows.append(me)
        ext_probs[f"MLP_PyTorch__{fs_name}"] = p_ext.astype(np.float32)

        torch.save({
            "state_dict": model_full.state_dict(),
            "in_dim": int(X_full.shape[1]),
            "feature_set": fs_name,
            "scaler_mean": z["scaler_mean"],
            "scaler_scale": z["scaler_scale"],
            "threshold": 0.5,
            "device_trained": str(eval_device),
        }, models_dir / f"MLP_PyTorch__{fs_name}.pt")

        # Controlled CPU vs GPU benchmark for every feature set
        devices_to_bench = [torch.device("cpu")]
        if has_cuda:
            devices_to_bench.append(torch.device("cuda:0"))

        for dev in devices_to_bench:
            # Warm-up run (not timed)
            w_model, _ = train_mlp_timed(X_full, y_full, dev, epochs=3, batch_size=BATCH_SIZE)
            _, _ = infer_mlp_timed(w_model, X_ext[:2048], dev, batch_size=1024)

            # Training benchmark: 3 repetitions
            for rep in range(1, 4):
                m_b, bt = train_mlp_timed(X_full, y_full, dev, epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED + rep)
                bench_rows.append({
                    "feature_set": fs_name,
                    "n_features": int(X_full.shape[1]),
                    "device": "gpu_a100" if dev.type == "cuda" else "cpu",
                    "phase": "train",
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "n_samples": int(len(X_full)),
                    "repeat": rep,
                    "h2d_s": round(bt["h2d_s"], 6),
                    "compute_s": round(bt["compute_s"], 6),
                    "d2h_s": round(bt["d2h_s"], 6),
                    "total_s": round(bt["total_s"], 6),
                    "samples_per_sec": round((len(X_full) * EPOCHS) / max(bt["total_s"], 1e-9), 2),
                    "peak_mem_alloc_mib": round(bt["peak_mem_alloc_bytes"] / (1024 ** 2), 4),
                    "peak_mem_res_mib": round(bt["peak_mem_res_bytes"] / (1024 ** 2), 4),
                })

            # Inference benchmark across batch sizes: 5 repetitions
            for bs in [256, 1024, 4096, len(X_ext)]:
                # Warm-up for this batch size
                _, _ = infer_mlp_timed(m_b, X_ext, dev, batch_size=bs)
                for rep in range(1, 6):
                    _, it = infer_mlp_timed(m_b, X_ext, dev, batch_size=bs)
                    bench_rows.append({
                        "feature_set": fs_name,
                        "n_features": int(X_full.shape[1]),
                        "device": "gpu_a100" if dev.type == "cuda" else "cpu",
                        "phase": "inference",
                        "batch_size": int(bs),
                        "epochs": 0,
                        "n_samples": int(len(X_ext)),
                        "repeat": rep,
                        "h2d_s": round(it["h2d_s"], 6),
                        "compute_s": round(it["compute_s"], 6),
                        "d2h_s": round(it["d2h_s"], 6),
                        "total_s": round(it["total_s"], 6),
                        "samples_per_sec": round(len(X_ext) / max(it["total_s"], 1e-9), 2),
                        "peak_mem_alloc_mib": 0.0,
                        "peak_mem_res_mib": 0.0,
                    })

    write_csv(data_dir / "ml_val_mlp.csv", val_rows)
    write_csv(data_dir / "ml_ext_mlp.csv", ext_rows)
    write_csv(data_dir / "mlp_gpu_benchmarks.csv", bench_rows)
    np.savez_compressed(data_dir / "mlp_ext_probs.npz", **ext_probs)

    print("\n=== MLP Internal Validation ===")
    for r in val_rows:
        print(f"  {r['feature_set']:10s} {r['fold']:16s} f1={r['f1']:.4f} ap={r['pr_auc_ap']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} fpr={r['fpr']:.4f}")
    print("\n=== MLP External Test ===")
    for r in ext_rows:
        print(f"  {r['feature_set']:10s} f1={r['f1']:.4f} ap={r['pr_auc_ap']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} fpr={r['fpr']:.4f} tp={r['tp']} fp={r['fp']} tn={r['tn']} fn={r['fn']}")
    print("PYTORCH_MLP_AND_GPU_BENCH_PASSED")


if __name__ == "__main__":
    main()
