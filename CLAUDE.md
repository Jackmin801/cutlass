# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is CUTLASS

CUTLASS is NVIDIA's open-source CUDA C++ template library for high-performance matrix-matrix multiplication (GEMM) and related computations. It targets NVIDIA GPU architectures from Volta through Blackwell. Starting with CUTLASS 4.x, it also includes **CuTe DSL**, a Python-native interface for writing high-performance CUDA kernels.

## Current Project: MoE + LoRA Pipeline

We are building a fused Mixture-of-Experts + LoRA inference pipeline on Blackwell (GB200 / SM100). The key files are:

- `moe_lora_pipeline.py` — Main pipeline: permute, GEMM1, LoRA1, SwiGLU, GEMM2, LoRA2, unpermute
- `cutlass_gemm_wrapper.py` — Wrapper around CUTLASS `Sm100GroupedBlockScaledGemmKernel` with fast SF layout conversion
- `fused_kernels.py` — Triton fused kernels (weighted unpermute, per-token LoRA)
- `meow.py` — Reference implementation (slow, per-expert Python loops)

Current performance: **9.1ms (17.1x vs meow.py 156ms)** at N=262144 tokens.

### Environment Setup

```bash
# The venv is at .venv — activate it for all work
source .venv/bin/activate

# Key packages installed:
# - nvidia-cutlass-dsl==4.4.2 (CuTe DSL)
# - torch==2.10.0+cu130 (PyTorch with CUDA 13.0)
# - cuda-bindings==13.0.3 (must be 13.0.x, NOT 13.2.x — 13.2 breaks cuda.bindings.driver)
# - triton==3.6.0

# IMPORTANT: Do NOT use torch.set_default_device('cuda') globally.
# The SF layout conversion JIT (cvt_sf_MKL_to_M32x4xrm_K4xrk_L) runs on CPU
# and segfaults if default device is CUDA.

# IMPORTANT: Do NOT use 'uv run' in this repo — the root pyproject.toml is for
# the C++ Python interface and will resync unwanted packages.
```

### Running the Pipeline

```bash
source .venv/bin/activate

# Run with correctness check + timing
python moe_lora_pipeline.py

# Toggle CUTLASS vs reference GEMM: set USE_CUTLASS = True/False in moe_lora_pipeline.py

# Run the CUTLASS wrapper standalone test
python cutlass_gemm_wrapper.py

# Run the Triton kernels standalone test
python fused_kernels.py
```

### Verifying Correctness

The pipeline compares against `meow_reference_forward()` (inlined from meow.py). Expected diffs:
- **Without CUTLASS** (USE_CUTLASS=False): max abs diff ~0.09 (BF16 accumulation order differences in LoRA _grouped_mm vs per-token matmul)
- **With CUTLASS**: max abs diff ~0.35 (additional FP8 + MXFP8 scale quantization error)
- Base GEMM + permute logic matches meow.py to machine epsilon (3e-8) when LoRA is disabled

### Key Architecture Decisions

1. **Permutation sorts by (expert_id, lora_id) compound key** — single argsort produces both expert-contiguous blocks for CUTLASS GEMM AND lora-contiguous groups for LoRA, eliminating a separate grouping step.

2. **CUTLASS GEMM uses MXFP8 format** (FP8E4M3FN data + FP8E8M0FNU scales, sf_vec_size=32). Weight scales are pre-converted to MMA layout at init. Activation scales use a precomputed GPU permutation index table (fast, ~15us) instead of the slow CPU JIT conversion.

3. **LoRA uses `F.grouped_mm` with jagged offsets** (the `offs` parameter) — no padding needed. Groups are contiguous after the fused sort. Weight gathering uses advanced indexing on pre-stored LoRA weights.

4. **Unpermute uses a Triton fused kernel** — `fused_weighted_unpermute` does weight * down + atomic scatter in one kernel launch.

5. **SwiGLU + GEMM2 quantization are fused** via `torch.compile(mode="reduce-overhead")`.

### Profiling

```bash
# Per-step GPU timing is built into moe_lora_pipeline.py — just run it

# nsys timeline (works in this pod, but no CUDA kernel traces due to k8s permissions):
nsys profile --stats=true -o /tmp/profile python moe_lora_pipeline.py

# NCU (needs 2025.1+ for SM100, current pod has 2024.3.2 which segfaults):
# See docs/ncu_setup.md for upgrade instructions
ncu --target-processes all python moe_lora_pipeline.py

# Quick env sanity check:
python -c "
import cuda.bindings.driver as drv; print('cuda.bindings.driver OK')
import cutlass; print('cutlass version:', cutlass.__version__)
import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())
"
```

### Performance Profile (N=262144, GB200)

```
Step 0 (permute+grouping): 1.5 ms — argsort by (expert, lora_id) + gather
Step 1 (GEMM1):            2.5 ms — compiled quant (0.9ms) + SF convert (0.3ms) + CUTLASS kernel (1.3ms, 92% FP8 peak)
Step 2 (LoRA1):            1.4 ms — F.grouped_mm jagged (0.4ms matmul) + weight gather + compiled scatter
Step 3+4 (SwiGLU+GEMM2):   1.5 ms — fused SwiGLU+quantize + CUTLASS kernel (0.6ms)
Step 5 (LoRA2):            1.0 ms — F.grouped_mm jagged
Step 6 (unpermute):        0.4 ms — Triton fused weighted scatter
Total:                     ~9 ms
```

The CUTLASS kernels run at 92% of FP8 tensor core peak. cute.jit compiled launch has ~0ms Python overhead. Remaining optimization targets are memory-bound operations (LoRA scatter, permute gather, quantization).

## Build Commands (C++)

CUTLASS uses CMake. Requires CUDA 11.4+, C++17, and CMake 3.19+.

```bash
mkdir build && cd build
cmake .. -DCUTLASS_NVCC_ARCHS="90a" -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
cmake --build . --target test_unit -j
```

Key CMake options:
- `CUTLASS_NVCC_ARCHS` — Target SM architectures (e.g., `"80"`, `"90a"`, `"100a"`)
- `CUTLASS_TEST_LEVEL` — Test thoroughness: 0=Sanity, 1=Release, 2=Exhaustive
- `CUTLASS_ENABLE_TESTS` — Build tests (ON by default)
- `CUTLASS_ENABLE_CUBLAS` — Enable cuBLAS for reference comparisons in tests
- `CUTLASS_ENABLE_HEADERS_ONLY` — Header-only mode, disables examples/tests/library
- `CUTLASS_LIBRARY_KERNELS` — Filter which kernels to instantiate (e.g., `"*sm90*"`)

## CuTe DSL (Python) Setup

```bash
cd python/CuTeDSL
./setup.sh          # for CUDA 12
./setup.sh --cu13   # for CUDA 13

python examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py
```

## Architecture Overview

### Two Programming Models

1. **CUTLASS C++** (`include/cutlass/`, `include/cute/`) — Header-only C++ template library
2. **CuTe DSL** (`python/CuTeDSL/`) — Python DSL built on CuTe concepts, compiles to CUDA via MLIR

### C++ Header Library Structure (`include/`)

**CuTe** (`include/cute/`) — Core layout algebra and tensor abstraction layer:
- `layout.hpp`, `stride.hpp`, `swizzle.hpp` — Layout algebra primitives
- `tensor.hpp` — Tensor type wrapping pointer + layout
- `atom/` — Hardware MMA/copy atoms (building blocks for collective operations)
- `algorithm/` — Partitioning, copying, and MMA algorithms
- `arch/` — Architecture-specific intrinsics

**CUTLASS** (`include/cutlass/`) — GEMM/Conv kernels built on CuTe:
- `gemm/` — GEMM hierarchy:
  - `thread/` → `warp/` → `threadblock/` (CUTLASS 2.x style)
  - `collective/` → `kernel/` → `device/` (CUTLASS 3.x style)
- `epilogue/` — Post-GEMM operations; `epilogue/fusion/` has EVT (Epilogue Visitor Tree) for fused operations
- `conv/` — Convolution operations (mirrors the gemm hierarchy)
- `arch/` — SM-specific instruction wrappers (mma, copy, barrier)
- `transform/` — Data type conversions and layout transforms

### Architecture-Generation Naming Convention

Files and classes use SM architecture prefixes:
- `sm70_` — Volta
- `sm75_` — Turing
- `sm80_` — Ampere
- `sm89_` — Ada Lovelace
- `sm90_` — Hopper (TMA, warp-specialized, wgmma)
- `sm100_` / `sm103_` — Blackwell (TMEM, 2SM, block-scaled types)
- `sm120_` / `sm121_` — Blackwell Geforce/Spark

### CUTLASS 3.x Kernel Composition Pattern (Hopper+)

Kernels are composed from orthogonal components via template parameters:
```
CollectiveMainloop + CollectiveEpilogue → Kernel → Device adapter
```

Key collective builders in `gemm/collective/builders/` simplify this by selecting implementations based on arch, data types, and scheduling policy.

### CuTe DSL Structure (`python/CuTeDSL/cutlass/`)

- `cute/` — Core CuTe DSL: layouts, tensors, copy/mma atoms, arch intrinsics
- `cute/experimental/` — Higher-level composable APIs (fragment-free copy/dot, auto TMA descriptors)
- `cutlass_dsl/` — DSL compiler infrastructure
- `base_dsl/` — Low-level IR generation
- `torch.py` — PyTorch integration
- `jax/` — JAX integration

### MMA Scale Factor Layout

The CUTLASS blockscaled GEMM kernel expects scale factors in a special MMA layout: `(32, 4, rest_m, 4, rest_k, L)`. This is a fixed permutation from the logical `(M, K/sf_vec_size)` layout, determined by how tcgen05 MMA instructions read scale factors. The `cutlass_gemm_wrapper.py` pre-computes a GPU permutation index table per (M, K, sf_vec_size) shape and applies it via indexed copy (~15us). See PTX docs for `tcgen05-mma-scale-factor-a-layout-1x`.
