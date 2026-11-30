
## 11-30 03:28 smoke-Qwen3-1p7B-math-dev-fixed_k4_b2-s0 failed (try 1)
fix: None
```
host terrier.csail.mit.edu  arch 8.6  job 20655  restart 
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:829: UserWarning: Can't initialize NVML
  warnings.warn("Can't initialize NVML")

Merging weights:   0%|          | 0/28 [00:00<?, ?it/s]
Merging weights: 100%|██████████| 28/28 [00:00<00:00, 1363.75it/s]
2026-11-30 03:24:27,295 - INFO - backend.py:312 - flashinfer.jit: RAFT_INCLUDE_DIR: /data/cl/u/mjwei/coverspec_env/prefix/include
2026-11-30 03:27:14 - [INFO] - (serve.model.graph_model) - Capturing CUDA graphs for batch sizes: [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]

Capturing graph:   0%|          | 0/12 [00:00<?, ?it/s]/var/spool/slurmd/job20655/slurm_script: line 20: 4141492 Bus error               (core dumped) python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --gpu a6000 --workload math --split dev --prompts data/math_dev.jsonl --policy fixed_k4_b2 --k 4 --b 0.02 --seed 0 --batch_size 16 --max_new_tokens 2048 --max_prompts 5 --out results_smoke/Qwen3-1.7B/math/fixed_k4_b2/seed0/dev

```

## 11-30 03:34 smoke-Qwen3-1p7B-math-dev-fixed_k8_b5-s0 failed (try 1)
fix: None
```
host doodle.csail.mit.edu  arch 8.6  job 20659  restart 
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:829: UserWarning: Can't initialize NVML
  warnings.warn("Can't initialize NVML")

Merging weights:   0%|          | 0/28 [00:00<?, ?it/s]
Merging weights: 100%|██████████| 28/28 [00:00<00:00, 1349.83it/s]
2026-11-30 03:25:29,591 - INFO - backend.py:312 - flashinfer.jit: RAFT_INCLUDE_DIR: /data/cl/u/mjwei/coverspec_env/prefix/include
2026-11-30 03:33:16 - [INFO] - (serve.model.graph_model) - Capturing CUDA graphs for batch sizes: [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]

Capturing graph:   0%|          | 0/12 [00:00<?, ?it/s]/var/spool/slurmd/job20659/slurm_script: line 20: 938461 Bus error               (core dumped) python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --gpu a6000 --workload math --split dev --prompts data/math_dev.jsonl --policy fixed_k8_b5 --k 8 --b 0.05 --seed 0 --batch_size 16 --max_new_tokens 2048 --max_prompts 5 --out results_smoke/Qwen3-1.7B/math/fixed_k8_b5/seed0/dev

```

## 11-30 04:05 test_sweep-Qwen3-1p7B-math-test-fixed_k4_b10-s0 failed (try 1)
fix: None
```
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/data/cl/u/mjwei/tinyml/engine/run.py", line 173, in <module>
    sys.exit(main())
             ^^^^^^
  File "/data/cl/u/mjwei/tinyml/engine/run.py", line 117, in main
    eng = Engine(args.model_id, args.k, args.b, max_batch=args.batch_size, max_context=max_context,
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/cl/u/mjwei/tinyml/engine/spec_engine.py", line 502, in __init__
    self.kv_pool = KVPool(config=cfg, capacity=capacity, device=device, dtype=dtype,
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/serve/model/model.py", line 93, in __init__
    self.init_attn_backend(kv_cache_class)
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/serve/model/model.py", line 112, in init_attn_backend
    wrappers, attn_fwd_metadata = kv_cache_class.dispatch_wrappers_and_metadata(
                                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/serve/request/kv_cache_ptr/pillar.py", line 135, in dispatch_wrappers_and_metadata
    attn_core_wrapper = BatchTopKAttention(
                        ^^^^^^^^^^^^^^^^^^^
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/serve/attention/backend.py", line 150, in __init__
    ).build_and_load()
      ^^^^^^^^^^^^^^^^
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/flashinfer/jit/core.py", line 152, in build_and_load
    self.build(verbose, need_lock=False)
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/flashinfer/jit/core.py", line 132, in build
    run_ninja(jit_env.FLASHINFER_JIT_DIR, self.ninja_path, verbose)
  File "/data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/flashinfer/jit/cpp_ext.py", line 239, in run_ninja
    raise RuntimeError(msg) from e
RuntimeError: Ninja build failed. Ninja output:
ninja: Entering directory `/data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/cached_ops'
ninja: warning: premature end of file; recovering
[1/7] /data/cl/u/mjwei/coverspec_env/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_1.cuda.o.d -DTORCH_EXTENSION_NAME=batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288 -DTORCH_API_INCLUDE_EXTENSION_H -DPy_LIMITED_API=0x03090000 -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1018\" -D_GLIBCXX_USE_CXX11_ABI=1 -isystem /data/cl/u/mjwei/coverspec_env/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12 -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/cl/u/mjwei/coverspec_env/cuda-12.8/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/csrc -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/tools/util/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/spdlog/include --compiler-options=-fPIC --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 --threads=1 -use_fast_math -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 -DNDEBUG -c /data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/generated/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_1.cu -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_1.cuda.o 
[2/7] /data/cl/u/mjwei/coverspec_env/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_0.cuda.o.d -DTORCH_EXTENSION_NAME=batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288 -DTORCH_API_INCLUDE_EXTENSION_H -DPy_LIMITED_API=0x03090000 -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1018\" -D_GLIBCXX_USE_CXX11_ABI=1 -isystem /data/cl/u/mjwei/coverspec_env/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12 -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/cl/u/mjwei/coverspec_env/cuda-12.8/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/csrc -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/tools/util/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/spdlog/include --compiler-options=-fPIC --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 --threads=1 -use_fast_math -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 -DNDEBUG -c /data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/generated/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_0.cu -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_0.cuda.o 
[3/7] /data/cl/u/mjwei/coverspec_env/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_2.cuda.o.d -DTORCH_EXTENSION_NAME=batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288 -DTORCH_API_INCLUDE_EXTENSION_H -DPy_LIMITED_API=0x03090000 -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1018\" -D_GLIBCXX_USE_CXX11_ABI=1 -isystem /data/cl/u/mjwei/coverspec_env/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12 -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/cl/u/mjwei/coverspec_env/cuda-12.8/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/csrc -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/tools/util/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/spdlog/include --compiler-options=-fPIC --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 --threads=1 -use_fast_math -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 -DNDEBUG -c /data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/generated/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_2.cu -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_2.cuda.o 
[4/7] /data/cl/u/mjwei/coverspec_env/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_3.cuda.o.d -DTORCH_EXTENSION_NAME=batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288 -DTORCH_API_INCLUDE_EXTENSION_H -DPy_LIMITED_API=0x03090000 -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1018\" -D_GLIBCXX_USE_CXX11_ABI=1 -isystem /data/cl/u/mjwei/coverspec_env/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12 -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/cl/u/mjwei/coverspec_env/cuda-12.8/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/csrc -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/tools/util/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/spdlog/include --compiler-options=-fPIC --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 --threads=1 -use_fast_math -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 -DNDEBUG -c /data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/generated/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_3.cu -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_3.cuda.o 
[5/7] /data/cl/u/mjwei/coverspec_env/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score.cuda.o.d -DTORCH_EXTENSION_NAME=batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288 -DTORCH_API_INCLUDE_EXTENSION_H -DPy_LIMITED_API=0x03090000 -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1018\" -D_GLIBCXX_USE_CXX11_ABI=1 -isystem /data/cl/u/mjwei/coverspec_env/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12 -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/cl/u/mjwei/coverspec_env/cuda-12.8/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/csrc -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/tools/util/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/spdlog/include --compiler-options=-fPIC --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 --threads=1 -use_fast_math -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 -DNDEBUG -c /data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/generated/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score.cu -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score.cuda.o 
[6/7] /data/cl/u/mjwei/coverspec_env/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_jit_pybind.cuda.o.d -DTORCH_EXTENSION_NAME=batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288 -DTORCH_API_INCLUDE_EXTENSION_H -DPy_LIMITED_API=0x03090000 -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1018\" -D_GLIBCXX_USE_CXX11_ABI=1 -isystem /data/cl/u/mjwei/coverspec_env/python/cpython-3.12.14-linux-x86_64-gnu/include/python3.12 -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include -isystem /data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /data/cl/u/mjwei/coverspec_env/cuda-12.8/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/csrc -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/cutlass/tools/util/include -isystem /data/cl/u/mjwei/tinyml/engine/SparseSpec/3rdparty/flashinfer/3rdparty/spdlog/include --compiler-options=-fPIC --expt-relaxed-constexpr -static-global-template-stub=false -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 --threads=1 -use_fast_math -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3 -DFLASHINFER_ENABLE_FP8_E5M2 -DNDEBUG -c /data/cl/u/mjwei/coverspec_env/.cache/flashinfer/86/generated/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_jit_pybind.cu -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_jit_pybind.cuda.o 
[7/7] c++ batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_0.cuda.o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_1.cuda.o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_2.cuda.o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_paged_kernel_mask_3.cuda.o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score.cuda.o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_jit_pybind.cuda.o -shared -L/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/lib -L/data/cl/u/mjwei/coverspec_env/cuda-12.8/lib64 -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -lcudart -o batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288/batch_attention_score_f16_f16_qo_heads_16_kv_heads_8_head_dim_128_verify_kv_len_524288.so
ninja: build stopped: Error writing to build log: Stale file handle.


```

## 11-30 04:09 test_sweep-Qwen3-1p7B-math-test-fixed_k16_b2-s0 failed (try 1)
fix: None
```
host terrier.csail.mit.edu  arch 8.6  job 20701  restart 
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:829: UserWarning: Can't initialize NVML
  warnings.warn("Can't initialize NVML")

Merging weights:   0%|          | 0/28 [00:00<?, ?it/s]
Merging weights: 100%|██████████| 28/28 [00:00<00:00, 1293.88it/s]
2026-11-30 04:03:49,595 - WARNING - backend.py:211 - flashinfer.jit: [LOGITS DUMP KERNEL]: CTA_TILE_Q=32 is not enough for max_len_verify_packed_qo=34.This potentially impact the accuracy of speculation.
2026-11-30 04:04:11,581 - INFO - backend.py:312 - flashinfer.jit: RAFT_INCLUDE_DIR: /data/cl/u/mjwei/coverspec_env/prefix/include
2026-11-30 04:06:45,996 - WARNING - backend.py:211 - flashinfer.jit: [LOGITS DUMP KERNEL]: CTA_TILE_Q=32 is not enough for max_len_verify_packed_qo=34.This potentially impact the accuracy of speculation.
2026-11-30 04:07:29 - [INFO] - (serve.model.graph_model) - Capturing CUDA graphs for batch sizes: [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]

Capturing graph:   0%|          | 0/12 [00:00<?, ?it/s]/var/spool/slurmd/job20701/slurm_script: line 20: 4148870 Bus error               (core dumped) python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --gpu a6000 --workload math --split test --prompts data/math_test.jsonl --policy fixed_k16_b2 --k 16 --b 0.02 --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 0 --out results/Qwen3-1.7B/math/fixed_k16_b2/seed0/test

```

## 11-30 04:11 test_sweep-Qwen3-1p7B-code-test-fixed_k4_b2-s0 failed (try 1)
fix: None
```
host terrier.csail.mit.edu  arch 8.6  job 20715  restart 
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
  import pynvml  # type: ignore[import]
/data/cl/u/mjwei/coverspec_env/venv/lib/python3.12/site-packages/torch/cuda/__init__.py:829: UserWarning: Can't initialize NVML
  warnings.warn("Can't initialize NVML")

Merging weights:   0%|          | 0/28 [00:00<?, ?it/s]
Merging weights: 100%|██████████| 28/28 [00:00<00:00, 1371.22it/s]
2026-11-30 04:04:29,498 - INFO - backend.py:312 - flashinfer.jit: RAFT_INCLUDE_DIR: /data/cl/u/mjwei/coverspec_env/prefix/include
2026-11-30 04:09:02 - [INFO] - (serve.model.graph_model) - Capturing CUDA graphs for batch sizes: [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]

Capturing graph:   0%|          | 0/12 [00:00<?, ?it/s]/var/spool/slurmd/job20715/slurm_script: line 20: 4149219 Bus error               (core dumped) python -m engine.run --model Qwen3-1.7B --model_id Qwen/Qwen3-1.7B --gpu a6000 --workload code --split test --prompts data/code_test.jsonl --policy fixed_k4_b2 --k 4 --b 0.02 --seed 0 --batch_size 16 --max_new_tokens 16384 --max_prompts 0 --out results/Qwen3-1.7B/code/fixed_k4_b2/seed0/test

```
