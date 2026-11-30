#!/usr/bin/env bash
# CoverSpec engine setup for the runner, with uv (no conda). Run ON A GPU NODE from the repo root:
#
#   srun -p standard --gres=gpu:1 -c 16 --mem=64G -t 3:00:00 bash engine/install.sh
#   srun -p debug --gres=gpu:a6000:1 -c 8 --mem=32G -t 1:00:00 bash engine/install.sh --models Qwen/Qwen3-1.7B --selftest
#
# Everything goes to $COVERSPEC_HOME (default: <repo>/../coverspec_env) on /data; see engine/env.sh.
# Steps (each is skipped if already done, so re-running is safe):
#   1. CUDA 12.8 toolkit (runfile, toolkit only, no root) -> $COVERSPEC_HOME/cuda-12.8
#      (the nodes only have CUDA 13.0; torch cu128 + FlashInfer 0.2.14 + RAFT 25.10 want 12.x)
#   2. uv venv (managed Python 3.12, has the headers JIT builds need) + torch 2.8.0 cu128 + deps
#   3. SparseSpec submodule (pinned) + FlashInfer fork + RAFT; our patch
#   4. FlashInfer fork (editable; kernels JIT-compile on first use); RAFT headers + rmm into $INSTALL_PREFIX
#   5. model weights into $HF_HOME
#   6. --selftest: 2 prompts x 64 tokens at k = 0, 4, 8, 16 (also JIT-compiles each k's kernels)
#
# Settings: COVERSPEC_HOME, CS_CUDA_HOME (an existing 12.x toolkit), CUDA_ARCH (8.0 A100 / 8.6 A6000),
#           TORCH_VERSION=2.8.0, TORCH_INDEX=https://download.pytorch.org/whl/cu128, MAX_JOBS=8
set -euo pipefail

MODELS="Qwen/Qwen3-1.7B Qwen/Qwen3-8B"
SELFTEST=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --selftest) SELFTEST=1; shift ;;
    -h|--help) sed -n 2,20p "$0"; exit 0 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SS="$REPO/engine/SparseSpec"
source "$REPO/engine/env.sh"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
CUDA_RUNFILE_URL="${CUDA_RUNFILE_URL:-https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run}"
export MAX_JOBS="${MAX_JOBS:-8}"
log() { echo -e "\n=== $* ==="; }
mkdir -p "$COVERSPEC_HOME" "$INSTALL_PREFIX"
log "COVERSPEC_HOME=$COVERSPEC_HOME"

# ---------------------------------------------------------------- 0. uv
if ! command -v uv >/dev/null; then
  log "0. installing uv -> $COVERSPEC_HOME/bin"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$COVERSPEC_HOME/bin" UV_NO_MODIFY_PATH=1 sh
  export PATH="$COVERSPEC_HOME/bin:$PATH"
fi
uv --version

# ---------------------------------------------------------------- 1. CUDA 12.8 toolkit
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  [[ -n "${CS_CUDA_HOME:-}" ]] && { echo "CS_CUDA_HOME=$CS_CUDA_HOME has no bin/nvcc"; exit 1; }
  log "1. CUDA 12.8 toolkit -> $CUDA_HOME (~5 GB download, ~10 min)"
  tmp="$COVERSPEC_HOME/tmp"; mkdir -p "$tmp"
  run="$tmp/$(basename "$CUDA_RUNFILE_URL")"
  if [[ ! -f "$run" ]]; then
    curl -L --fail -o "$run.part" "$CUDA_RUNFILE_URL"
    mv -f "$run.part" "$run"
  fi
  sh "$run" --silent --toolkit --toolkitpath="$CUDA_HOME" --no-man-page --override --tmpdir="$tmp"
  rm -f "$run"
fi
"$CUDA_HOME/bin/nvcc" --version | tail -1
gcc --version | head -1          # CUDA 12.8 supports gcc <= 14 (nodes have 13.3)

# ---------------------------------------------------------------- 2. venv + python deps
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
  log "2. uv venv $VIRTUAL_ENV (managed Python 3.12)"
  uv venv "$VIRTUAL_ENV" --python 3.12 --python-preference only-managed
fi
if ! python -c "import torch; assert torch.__version__.startswith('$TORCH_VERSION') and torch.version.cuda.startswith('12.8')" 2>/dev/null; then
  log "2. torch $TORCH_VERSION (cu128)"
  uv pip install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
fi
# Runtime deps of SparseSpec (serve/ imports: numba, wandb, tabulate, jinja2, triton via torch),
# FlashInfer's install_requires, our engine/analysis/predictor/sim, plus build tools.
# transformers < 5: SparseSpec's config loader was written against 4.x.
# cmake < 4: RAFT/rapids-cmake needs >= 3.30.4; 4.x drops compat some CPM deps still rely on.
uv pip install "torch==$TORCH_VERSION" \
  "transformers>=4.51,<5" huggingface_hub safetensors tokenizers \
  numpy pandas pyarrow scipy matplotlib tabulate tqdm jinja2 numba wandb \
  ninja "cmake>=3.30.4,<4" "setuptools>=77" "packaging>=24.2" wheel \
  requests pynvml einops "nvidia-cudnn-frontend>=1.13.0" \
  --index-strategy unsafe-best-match --extra-index-url "$TORCH_INDEX"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
if [[ -z "${CUDA_ARCH:-}" ]]; then
  source "$REPO/engine/env.sh"          # now that torch exists, detect the arch
fi
[[ -n "${CUDA_ARCH:-}" ]] || { echo "no GPU visible and CUDA_ARCH unset: run on a GPU node (srun --gres=gpu:1 ...)"; exit 1; }
log "GPU arch $CUDA_ARCH"

# ---------------------------------------------------------------- 3. SparseSpec + deps + patch
log "3. SparseSpec submodule (pinned) + FlashInfer fork + RAFT (vLLM fork and eval suite skipped)"
git -C "$REPO" submodule update --init engine/SparseSpec
git -C "$SS" submodule update --init --recursive 3rdparty/flashinfer 3rdparty/raft
PATCH="$REPO/engine/patches/sparsespec.patch"
if git -C "$SS" apply --reverse --check "$PATCH" 2>/dev/null; then
  log "3. patch already applied"
else
  log "3. applying $PATCH"
  git -C "$SS" apply "$PATCH"
fi

FI_PATCH="$REPO/engine/patches/flashinfer.patch"     # A6000: 1 CTA/SM in the cooperative persistent kernel
if git -C "$SS/3rdparty/flashinfer" apply --reverse --check "$FI_PATCH" 2>/dev/null; then
  log "3. flashinfer patch already applied"
else
  log "3. applying $FI_PATCH"
  git -C "$SS/3rdparty/flashinfer" apply "$FI_PATCH"
fi

# ---------------------------------------------------------------- 4. builds
if ! python -c "import flashinfer, os; assert '3rdparty/flashinfer' in os.path.realpath(flashinfer.__file__)" 2>/dev/null; then
  log "4. SparseSpec's FlashInfer fork (editable; kernels JIT-compile at first use)"
  uv pip uninstall flashinfer flashinfer-python 2>/dev/null || true
  uv pip install --no-build-isolation --no-deps -e "$SS/3rdparty/flashinfer"
fi
if [[ ! -f "$INSTALL_PREFIX/lib/librmm.so" || ! -d "$INSTALL_PREFIX/include/raft" ]]; then
  log "4. RAFT headers + rmm -> $INSTALL_PREFIX"
  (cd "$SS/3rdparty/raft" && INSTALL_PREFIX="$INSTALL_PREFIX" PARALLEL_LEVEL="$MAX_JOBS" \
     CMAKE_PREFIX_PATH="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc" ./build.sh libraft --no-nvtx)
  # rmm comes in through rapids-cmake's CPM; if its install step didn't land in the prefix,
  # copy the built library (and its logger dependency) and headers from the build tree.
  if [[ ! -f "$INSTALL_PREFIX/lib/librmm.so" ]]; then
    B="$SS/3rdparty/raft/cpp/build"
    mkdir -p "$INSTALL_PREFIX/lib" "$INSTALL_PREFIX/include"
    find "$B" -name 'librmm.so*' -exec cp -P {} "$INSTALL_PREFIX/lib/" \;
    find "$B" -name 'librapids_logger.so*' -exec cp -P {} "$INSTALL_PREFIX/lib/" \;
    for inc in "$B"/_deps/rmm-src/cpp/include "$B"/_deps/rapids_logger-src/include "$B"/_deps/rmm-build/include; do
      [[ -d "$inc" ]] && cp -rn "$inc"/. "$INSTALL_PREFIX/include/"
    done
  fi
fi
[[ -f "$INSTALL_PREFIX/lib/librmm.so" && -d "$INSTALL_PREFIX/include/raft" ]] \
  || { echo "RAFT/rmm not found under $INSTALL_PREFIX (need include/raft and lib/librmm.so)"; exit 1; }
uv pip install --no-deps -e "$SS"
python - <<'PY'
import os, flashinfer, triton
print("flashinfer", flashinfer.__version__, "from", os.path.dirname(flashinfer.__file__))
print("triton", triton.__version__)
import engine.spec_engine  # noqa: F401  (SparseSpec + our hooks import cleanly)
print("engine imports OK")
PY

# ---------------------------------------------------------------- 5. weights
log "5. model weights -> $HF_HOME"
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
log "done. In every shell / Slurm job:  source $REPO/engine/env.sh"
