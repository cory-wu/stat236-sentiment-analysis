#!/bin/bash
# Pod setup for the grid comparison: install deps once, then run pod_job.py with the given args.
# Usage: bash pod_setup.sh <out_dir> [pod_job args...]
set -e
cd /workspace/job
OUT=$1; shift
mkdir -p "$OUT"
if [ ! -f .deps_ok ]; then
  pip install -q -U "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126 > "$OUT/pip.log" 2>&1
  pip uninstall -y -q torchvision torchaudio >> "$OUT/pip.log" 2>&1 || true
  pip install -q "transformers==5.10.2" scikit-learn pandas pyarrow >> "$OUT/pip.log" 2>&1
  python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())" >> "$OUT/pip.log"
  touch .deps_ok
fi
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=true
python pod_job.py --data /workspace/job/data --out "$OUT" "$@"
