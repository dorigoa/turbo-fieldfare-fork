# usage: scratch/qwen4-venv/bin/python -I fetch_mlx.py [local_dir]
# Downloads the pinned MLX checkpoint with snapshot_download (S9, step 1).
import sys

from huggingface_hub import snapshot_download

REPO = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"

local_dir = sys.argv[1] if len(sys.argv) > 1 else "scratch/qwen4-mlx"
path = snapshot_download(REPO, revision=REVISION, local_dir=local_dir)
print("downloaded to", path)