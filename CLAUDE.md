# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is CUTLASS

CUTLASS is NVIDIA's open-source CUDA C++ template library for high-performance matrix-matrix multiplication (GEMM) and related computations. It targets NVIDIA GPU architectures from Volta through Blackwell. Starting with CUTLASS 4.x, it also includes **CuTe DSL**, a Python-native interface for writing high-performance CUDA kernels.

## Build Commands (C++)

CUTLASS uses CMake. Requires CUDA 11.4+, C++17, and CMake 3.19+.

```bash
# Configure (specify target GPU arch to reduce compile time)
mkdir build && cd build
cmake .. -DCUTLASS_NVCC_ARCHS="90a" -DCMAKE_BUILD_TYPE=Release

# Build everything
cmake --build . -j

# Build only unit tests
cmake --build . --target test_unit -j

# Build a specific test subsystem
cmake --build . --target test_unit_gemm -j
cmake --build . --target test_unit_gemm_device -j

# Build and run a specific example
cmake --build . --target 00_basic_gemm -j

# Build the profiler
cmake --build . --target cutlass_profiler -j

# Build the CUTLASS library (kernel instantiations)
cmake --build . --target cutlass_library -j
```

Key CMake options:
- `CUTLASS_NVCC_ARCHS` — Target SM architectures (e.g., `"80"`, `"90a"`, `"100a"`)
- `CUTLASS_TEST_LEVEL` — Test thoroughness: 0=Sanity, 1=Release, 2=Exhaustive
- `CUTLASS_ENABLE_TESTS` — Build tests (ON by default)
- `CUTLASS_ENABLE_CUBLAS` — Enable cuBLAS for reference comparisons in tests
- `CUTLASS_ENABLE_HEADERS_ONLY` — Header-only mode, disables examples/tests/library
- `CUTLASS_LIBRARY_KERNELS` — Filter which kernels to instantiate (e.g., `"*sm90*"`)

### Running Tests

```bash
# Run all tests
cd build && ctest

# Run a specific test binary directly
./bin/cutlass_test_unit_gemm_device

# Run specific GTest cases
./bin/cutlass_test_unit_gemm_device --gtest_filter="*SM90*"
```

## CuTe DSL (Python) Setup

```bash
# Install CuTe DSL dependencies
cd python/CuTeDSL
./setup.sh          # for CUDA 12
./setup.sh --cu13   # for CUDA 13

# Run a CuTe DSL example
python examples/python/CuTeDSL/cute/gemm_hopper.py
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

Scheduling policies: `KernelTmaWarpSpecialized`, `KernelTmaWarpSpecializedCooperative`, `KernelTmaWarpSpecializedPingpong` (Hopper); persistent tile schedulers for SM100+.

### CuTe DSL Structure (`python/CuTeDSL/cutlass/`)

- `cute/` — Core CuTe DSL: layouts, tensors, copy/mma atoms, arch intrinsics
- `cute/experimental/` — Higher-level composable APIs (fragment-free copy/dot, auto TMA descriptors)
- `cutlass_dsl/` — DSL compiler infrastructure
- `base_dsl/` — Low-level IR generation
- `torch.py` — PyTorch integration
- `jax/` — JAX integration

### Tools (`tools/`)

- `profiler/` — CUTLASS Profiler: benchmarks kernel configurations from the CUTLASS library
- `library/` — CUTLASS Library: generated kernel instantiations with a unified API; kernel generation scripts live in `python/cutlass_library/`
- `util/` — Shared test/example utilities (reference implementations, device memory helpers)

### Tests (`test/`)

- `test/unit/` — GTest unit tests organized by component (`gemm/`, `conv/`, `cute/`, `epilogue/`, etc.)
- `test/unit/gemm/device/` — End-to-end GEMM device tests (most important for validating kernels)
- `test/examples/` — Tests that build and run examples

### Examples (`examples/`)

Numbered examples (`00_basic_gemm` through `112_blackwell_ssd`) demonstrate progressively more advanced features. Python DSL examples are under `examples/python/CuTeDSL/`, organized by architecture (`ampere/`, `hopper/`, `blackwell/`).
