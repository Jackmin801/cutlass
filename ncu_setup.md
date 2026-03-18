# NCU (Nsight Compute) Setup for GB200 / SM100

## Current Status

- **Installed**: NCU 2024.3.2 — does NOT support SM100 (Blackwell). Segfaults on launch.
- **Needed**: NCU 2025.1+ for SM100 support.
- **nsys**: 2024.7.1 is installed and runs, but CUDA kernel traces are blocked by k8s permissions.

## Problem 1: NCU Version Too Old

NCU 2024.3.2 predates SM100 (Blackwell) support. The CUDA injection library crashes:

```
[dev-gpu:125271:0:125271] Caught signal 11 (Segmentation fault)
==WARNING== Failed to load Nsight Compute CUDA modules.
libcuda-injection.so(+0x463784)
```

### Fix: Upgrade NCU

Option A — pip install (easiest):
```bash
pip install nvidia-nsight-compute
```

Option B — download from NVIDIA:
```bash
# Get the latest .deb or .run from:
# https://developer.nvidia.com/tools-overview/nsight-compute/get-started
# Need version 2025.1.0+ for SM100

# Example for .deb on aarch64:
wget https://developer.download.nvidia.com/devtools/repos/ubuntu2404/arm64/nsight-compute-2025.1.1_2025.1.1.4-1_arm64.deb
dpkg -i nsight-compute-2025.1.1_2025.1.1.4-1_arm64.deb
```

Option C — use the container-bundled version:
```bash
# Check if a newer version exists in the CUDA toolkit
ls /usr/local/cuda*/nsight-compute*/ncu 2>/dev/null
find / -name "ncu" -newer /opt/nvidia/nsight-compute/2024.3.2/ncu 2>/dev/null
```

### Verify NCU version supports SM100

```bash
ncu --version
# Should show 2025.1.0 or later

# Quick test
ncu --target-processes all --launch-count 1 python -c "
import torch
a = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
torch.mm(a, a)
torch.cuda.synchronize()
"
```

## Problem 2: K8s Permissions for GPU Profiling

GPU hardware counters require elevated permissions. In a k8s pod, you typically need:

### Check current permissions

```bash
# Check if perf events are allowed
cat /proc/sys/kernel/perf_event_paranoid
# -1 = allow all, 0 = allow non-root, 1 = restricted, 2 = disallow
# Needs to be <= 0 for NCU, ideally -1

# Check if we have CAP_SYS_ADMIN
grep -i cap /proc/self/status

# Check if NVML/driver access works
nvidia-smi
```

### Fix permissions (choose one)

**Option A: Set perf_event_paranoid (requires host access or privileged container)**
```bash
# On the host or in a privileged container:
echo -1 > /proc/sys/kernel/perf_event_paranoid
# Or: sysctl -w kernel.perf_event_paranoid=-1
```

**Option B: Pod spec changes (requires cluster admin)**

Add to the pod/deployment spec:
```yaml
spec:
  containers:
  - name: dev-gpu
    securityContext:
      privileged: true
      # OR more granular:
      capabilities:
        add:
        - SYS_ADMIN
        - SYS_PTRACE
```

Or use seccomp unconfined:
```yaml
spec:
  containers:
  - name: dev-gpu
    securityContext:
      seccompProfile:
        type: Unconfined
```

**Option C: NVIDIA device plugin config**

Some k8s GPU operators support profiling mode:
```yaml
# In the GPU operator or device plugin config:
nvidia.com/gpu.deploy.profiling: "true"
```

### Verify permissions work

```bash
# Test with nsys first (lower permission requirements):
nsys profile --stats=true -t cuda -o /tmp/test_profile python -c "
import torch
a = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
for _ in range(10): torch.mm(a, a)
torch.cuda.synchronize()
"
# Check that "CUDA kernel" section appears in output (not SKIPPED)

# Then test NCU:
ncu --target-processes all --set full --launch-count 1 python -c "
import torch
a = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
torch.mm(a, a)
torch.cuda.synchronize()
"
# Should show kernel metrics (not segfault or permission denied)
```

## Using NCU for the MoE+LoRA Pipeline

Once NCU works, profile specific kernels:

```bash
source .venv/bin/activate

# Profile the CUTLASS GEMM kernel (skip warmup iterations)
ncu --target-processes all \
    --set full \
    --launch-skip 50 --launch-count 5 \
    --kernel-name "regex:.*sm100.*" \
    -o /tmp/gemm_profile \
    python moe_lora_pipeline.py

# Profile the Triton kernels
ncu --target-processes all \
    --set full \
    --launch-skip 50 --launch-count 5 \
    --kernel-name "regex:.*triton.*" \
    -o /tmp/triton_profile \
    python moe_lora_pipeline.py

# Profile F.grouped_mm (LoRA)
ncu --target-processes all \
    --set full \
    --launch-skip 50 --launch-count 5 \
    --kernel-name "regex:.*grouped.*|.*cutlass.*gemm.*" \
    -o /tmp/lora_profile \
    python moe_lora_pipeline.py
```

### What to look for in NCU output

1. **Memory throughput**: Compare L1/L2/HBM achieved vs theoretical peak (8 TB/s HBM on GB200)
2. **Compute throughput**: Compare achieved FLOPS vs peak (2.5 PFLOPS FP8, 1.25 PFLOPS BF16)
3. **Occupancy**: Active warps per SM — low occupancy for skinny LoRA shapes (K=16) is expected
4. **Warp stall reasons**: Memory vs compute vs barrier — tells you if fusion would help
5. **Roofline**: Memory-bound vs compute-bound classification per kernel

### Key kernels to profile

| Kernel | Expected bound | What to check |
|--------|---------------|---------------|
| CUTLASS blockscaled GEMM | Compute (92% FP8) | Already near-optimal, check if epilogue has spare bandwidth for LoRA fusion |
| F.grouped_mm (LoRA pass A) | Memory | Weight reuse across tokens, L2 hit rate |
| F.grouped_mm (LoRA pass B) | Memory | Small K=16, check occupancy |
| Triton fused unpermute | Memory | Atomic add contention, write coalescing |
| torch.compile quantize | Memory | Check if fused kernel is hitting bandwidth |

## nsys (Nsight Systems) — Works Now

nsys captures timeline data without hardware counters. Useful for:
- Kernel launch gaps (Python dispatch overhead)
- Overlap between streams
- CPU-GPU synchronization points

```bash
nsys profile --stats=true -t cuda,nvtx -o /tmp/profile python moe_lora_pipeline.py
# Note: CUDA kernel traces may be blocked by k8s permissions
# NVTX ranges and OS runtime stats still work
```
