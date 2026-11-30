#!/usr/bin/env bash
# CoverSpec engine setup for the runner. Run ON A GPU NODE (kernels compile for the GPU it finds),
# from the repository root:
#
#   bash engine/install.sh                      # environment + kernels + both models' weights
#   bash engine/install.sh --models Qwen/Qwen3-1.7B --selftest
#
# Steps (each is skipped if already done, so re-running is safe):
#   1. conda env "coverspec" (python 3.12, cmake), PyTorch for CUDA 12.8
#   2. SparseSpec submodule at the pinned commit + its FlashInfer fork and RAFT headers
#      (SparseSpec's vLLM fork and math-eval suite are only for its own baselines: skipped)
#   3. our patch (engine/patches/sparsespec.patch)
#   4. build the customized FlashInfer; SparseSpec's own kernels JIT-compile on first use
#   5. download model weights into $HF_HOME
#   6. --selftest: 2 prompts x 64 tokens at k = 0, 4, 8, 16 (also pre-compiles each k's kernels)
#
# Settings (environment variables):
#   ENV_NAME=coverspec  TORCH_VERSION=2.8.0  TORCH_INDEX=https://download.pytorch.org/whl/cu128
#   CUDA_ARCH=8.0 (A100) / 8.6 (A6000) / 9.0a (H100); detected with nvidia-smi if unset
#   HF_HOME (where weights go; put it on a shared drive so every node sees one copy)
#   FLASHINFER_WORKSPACE_BASE (JIT cache; defaults to ~/.cache/flashinfer)
#   MAX_JOBS (parallel compile jobs, default 8)
set -euo pipefail

MODELS="Qwen/Qwen3-1.7B Qwen/Qwen3-8B"
SELFTEST=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --selftest) SELFTEST=1; shift ;;
    -h|--help) sed -n 2,25p "$0"; exit 0 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SS="$REPO/engine/SparseSpec"
ENV_NAME="${ENV_NAME:-coverspec}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
export MAX_JOBS="${MAX_JOBS:-8}"
log() { echo -e "\n=== $* ==="; }

# ---------------------------------------------------------------- 0. GPU
if [[ -z "${CUDA_ARCH:-}" ]]; then
  if ! command -v nvidia-smi >/dev/null; then
    echo "nvidia-smi not found: run this on a GPU node (or set CUDA_ARCH)"; exit 1
  fi
  CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')"
  [[ "$CUDA_ARCH" == "9.0" ]] && CUDA_ARCH="9.0a"
fi
export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH"
export FLASHINFER_CUDA_ARCH_LIST="$CUDA_ARCH"
log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)  arch $CUDA_ARCH"
if ! command -v nvcc >/dev/null; then
  echo "nvcc not found. Load the CUDA toolkit first (e.g. 'module load cuda/12.8'), then re-run."; exit 1
fi
nvcc --version | tail -1

# ---------------------------------------------------------------- 1. environment
if ! command -v conda >/dev/null; then
  echo "conda not found (load miniconda/anaconda first)"; exit 1
fi
eval "$(conda shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  log "1. creating conda env $ENV_NAME"
  conda create -y -n "$ENV_NAME" python=3.12 cmake
fi
conda activate "$ENV_NAME"
if ! python -c "import torch; assert torch.__version__.startswith('$TORCH_VERSION')" 2>/dev/null; then
  log "1. installing torch $TORCH_VERSION"
  pip install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
fi
pip install -q "transformers>=4.51" huggingface_hub safetensors pandas pyarrow numpy tabulate tqdm jinja2 \
  ninja "datasets==3.0.1" scipy numba wandb
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

# ---------------------------------------------------------------- 2. SparseSpec + deps
log "2. SparseSpec submodule (pinned) + FlashInfer fork + RAFT"
git -C "$REPO" submodule update --init engine/SparseSpec
git -C "$SS" submodule update --init --recursive 3rdparty/flashinfer 3rdparty/raft

# ---------------------------------------------------------------- 3. patch
PATCH="$REPO/engine/patches/sparsespec.patch"
if git -C "$SS" apply --reverse --check "$PATCH" 2>/dev/null; then
  log "3. patch already applied"
else
  log "3. applying $PATCH"
  git -C "$SS" apply "$PATCH"
fi

# ---------------------------------------------------------------- 4. builds
if ! python -c "import flashinfer, os; assert '3rdparty/flashinfer' in os.path.realpath(flashinfer.__file__)" 2>/dev/null; then
  log "4. building SparseSpec's FlashInfer fork (takes a while)"
  pip uninstall -y flashinfer flashinfer-python 2>/dev/null || true
  (cd "$SS/3rdparty/flashinfer" && pip install --no-build-isolation --verbose --editable .)
fi
if [[ ! -f "$REPO/engine/.raft_built" ]]; then
  log "4. RAFT headers"
  (cd "$SS/3rdparty/raft" && ./build.sh libraft) && touch "$REPO/engine/.raft_built"
fi
pip install -q --no-deps -e "$SS"
python -c "import os, flashinfer, triton; print('flashinfer', flashinfer.__version__, 'from', os.path.dirname(flashinfer.__file__)); print('triton', triton.__version__)"

# ---------------------------------------------------------------- 5. weights
log "5. model weights -> ${HF_HOME:-~/.cache/huggingface}"
for m in $MODELS; do
  python -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model']))"
done

# ---------------------------------------------------------------- 6. self-test
if [[ "$SELFTEST" == 1 ]]; then
  log "6. self-test (2 prompts x 64 tokens per k; first run of each k JIT-compiles kernels)"
  first_model="$(echo $MODELS | awk '{print $1}')"
  name="${first_model##*/}"
  out="$REPO/selftest/$name"
  rm -rf "$out"
  for k in 0 4 8 16; do
    if [[ "$k" == 0 ]]; then b=0; policy=vanilla; else b=0.05; policy="fixed_k${k}_b5"; fi
    (cd "$REPO" && python -m engine.run --model "$name" --model_id "$first_model" --workload math --split dev \
        --prompts data/math_dev.jsonl --k "$k" --b "$b" --max_prompts 2 --max_new_tokens 64 \
        --warmup_tokens 0 --out "$out/$name/math/$policy/seed0/dev")
  done
  (cd "$REPO/analysis" && python watch_logs.py --results "$out" --out "$out/processed" --once) || true
  echo "self-test logs under $out; checker report: $out/processed/STATUS.md"
fi
log "done. Activate with: conda activate $ENV_NAME"
