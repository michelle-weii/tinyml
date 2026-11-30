# CoverSpec runtime environment (uv, no conda). Source it in every shell and Slurm job:
#     source engine/env.sh
# Everything lives under $COVERSPEC_HOME on the shared /data drive, because Slurm jobs on this
# cluster cannot write to the AFS home directory (~/.cache, ~/.triton, ... all fail there).
_CS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export COVERSPEC_REPO="$_CS_REPO"
export COVERSPEC_HOME="${COVERSPEC_HOME:-$(dirname "$_CS_REPO")/coverspec_env}"

# CUDA 12.8 toolkit (matches torch cu128). The nodes only ship CUDA 13.0 in /usr/local/cuda,
# which can't build against torch cu128 / FlashInfer 0.2.14 / RAFT. Override with CS_CUDA_HOME.
export CUDA_HOME="${CS_CUDA_HOME:-$COVERSPEC_HOME/cuda-12.8}"
export CUDA_PATH="$CUDA_HOME"

# SparseSpec's top-k op looks for RAFT headers and librmm.so under $INSTALL_PREFIX
# (checked before $CONDA_PREFIX), so this replaces the conda env prefix.
export INSTALL_PREFIX="$COVERSPEC_HOME/prefix"

export VIRTUAL_ENV="$COVERSPEC_HOME/venv"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$(dirname "$_CS_REPO")/bin:$PATH"
export LD_LIBRARY_PATH="$INSTALL_PREFIX/lib:$INSTALL_PREFIX/lib64:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# caches off AFS
export UV_CACHE_DIR="$COVERSPEC_HOME/cache/uv"
export UV_PYTHON_INSTALL_DIR="$COVERSPEC_HOME/python"
export XDG_CACHE_HOME="$COVERSPEC_HOME/cache"
export PIP_CACHE_DIR="$COVERSPEC_HOME/cache/pip"
export HF_HOME="${HF_HOME:-$COVERSPEC_HOME/hf}"
export FLASHINFER_WORKSPACE_BASE="$COVERSPEC_HOME"      # JIT kernels -> $COVERSPEC_HOME/.cache/flashinfer/<ver>/<arch>
export FLASHINFER_JIT_SKIP_EXISTING=1                # load compiled kernels without re-running ninja (patches/flashinfer.patch)
export TRITON_CACHE_DIR="$COVERSPEC_HOME/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$COVERSPEC_HOME/cache/inductor"
export NUMBA_CACHE_DIR="$COVERSPEC_HOME/cache/numba"
export MPLCONFIGDIR="$COVERSPEC_HOME/cache/matplotlib"
# W&B (engine/wandb_log.py): online if a key file exists, else offline (upload later: wandb sync)
export WANDB_DIR="$COVERSPEC_HOME/wandb" WANDB_CONFIG_DIR="$COVERSPEC_HOME/wandb/config" WANDB_PROJECT="${WANDB_PROJECT:-coverspec}"
export WANDB_DATA_DIR="$COVERSPEC_HOME/wandb/data" WANDB_CACHE_DIR="$COVERSPEC_HOME/wandb/cache" WANDB_ARTIFACT_DIR="$COVERSPEC_HOME/wandb/artifacts"
# key from: $WANDB_API_KEY, else $COVERSPEC_HOME/wandb_api_key, else a netrc on /data
# ($CS_WANDB_NETRC, default <repo>/../.wandb-home/.netrc; AFS ~/.netrc is unreadable in jobs)
if [[ -z "${WANDB_API_KEY:-}" && -r "$COVERSPEC_HOME/wandb_api_key" ]]; then
  export WANDB_API_KEY="$(tr -d '[:space:]' < "$COVERSPEC_HOME/wandb_api_key")"
fi
_CS_NETRC="${CS_WANDB_NETRC:-$(dirname "$COVERSPEC_REPO")/.wandb-home/.netrc}"
if [[ -z "${WANDB_API_KEY:-}" && -r "$_CS_NETRC" ]]; then
  _k="$(python3 -c 'import netrc,sys; a=netrc.netrc(sys.argv[1]).authenticators("api.wandb.ai"); print(a[2] if a else "")' "$_CS_NETRC" 2>/dev/null)"
  [[ -n "$_k" ]] && export WANDB_API_KEY="$_k"
  unset _k
fi
unset _CS_NETRC
[[ -n "${WANDB_API_KEY:-}" ]] || export WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p "$WANDB_DIR" 2>/dev/null || true
export TOKENIZERS_PARALLELISM=false

# GPU arch. nvidia-smi is broken on these nodes (NVML driver/library mismatch), so ask torch.
# A100 -> 8.0, A6000 -> 8.6. Kernels JIT-compile for this on first use (cached per arch).
if [[ -z "${CUDA_ARCH:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  CUDA_ARCH="$("$VIRTUAL_ENV/bin/python" - 2>/dev/null <<'PY'
import torch
if torch.cuda.is_available():
    m, n = torch.cuda.get_device_capability(0)
    print(f"{m}.{n}" + ("a" if m >= 9 else ""))
PY
)"
fi
if [[ -n "${CUDA_ARCH:-}" ]]; then
  export CUDA_ARCH TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" FLASHINFER_CUDA_ARCH_LIST="$CUDA_ARCH"
fi
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" 2>/dev/null || true
unset _CS_REPO
