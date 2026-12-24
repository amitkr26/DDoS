#!/bin/bash
#SBATCH --job-name=ddos_pt_check
#SBATCH --account=cdacd
#SBATCH --qos=chuk_delhi
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=/home/amitkumar/DDoS/logs/pytorch_check_%j.out
#SBATCH --error=/home/amitkumar/DDoS/logs/pytorch_check_%j.err

set -euo pipefail
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv

PY="/home/apps1/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python"
test -x "$PY" || { echo "Missing $PY"; exit 1; }

"$PY" - <<'PY'
import sys
print("Python:", sys.version)
for pkg in ["torch", "numpy", "pandas", "scipy", "sklearn", "pyarrow", "matplotlib", "joblib"]:
    try:
        m = __import__(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {pkg}: MISSING ({e})")

import torch
print("torch.version.cuda:", torch.version.cuda)
print("cuda.is_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_count:", torch.cuda.device_count())
    print("device_name:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("matmul_sum:", float(y.sum().item()))
    print("PYTORCH_GPU_VERIFIED")
else:
    print("PYTORCH_CUDA_NOT_AVAILABLE")
PY
