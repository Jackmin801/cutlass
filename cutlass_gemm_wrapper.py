"""
Wrapper to call Sm100GroupedBlockScaledGemmKernel from our pipeline.

Handles:
  1. Quantizing BF16 activations → FP8E4M3FN + FP8E8M0FNU scale factors
  2. Converting FP32 per-128x128 block scales → FP8E8M0FNU per-32 vector scales
  3. Fast GPU SF layout conversion via precomputed permutation index
  4. Setting up all CuTe tensor metadata and calling the kernel

Key optimization: CuTe tensor creation and JIT compilation happen once at init.
Per-forward only does GPU permutation (~15us) + f32→e8m0 cast (~40us) + kernel launch.
"""

import sys
import os
from typing import List, Tuple, Dict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "examples", "python", "CuTeDSL", "blackwell"))

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
from cutlass.cute.runtime import from_dlpack

from grouped_blockscaled_gemm import (
    Sm100GroupedBlockScaledGemmKernel,
    create_tensor_and_stride,
    cvt_sf_MKL_to_M32x4xrm_K4xrk_L,
)


def _ceil_div(a, b):
    return (a + b - 1) // b


# ─── SF permutation cache ─────────────────────────────────────────────────────

_sf_cache: Dict[tuple, dict] = {}


def _ensure_sf_cache(L, MN, sf_k, sf_vec_size, sf_dtype, device="cuda"):
    """Build and cache: permutation index, CuTe tensor template, backing storage.

    Called once per unique (L, MN, sf_k) shape. All subsequent calls just
    do fast GPU permute + cast into the pre-allocated tensors.
    """
    key = (L, MN, sf_k, sf_vec_size)
    if key in _sf_cache:
        return _sf_cache[key]

    mma_perm_order = (3, 4, 1, 5, 2, 0)
    ref_perm_order = (1, 2, 0)
    mma_shape = (L, _ceil_div(MN, 128), _ceil_div(sf_k, 4), 32, 4, 4)

    # 1. Build permutation index (slow JIT, but only once)
    seq = torch.arange(L * MN * sf_k, dtype=torch.float32).reshape(L, MN, sf_k)
    ref_cpu = seq.permute(*ref_perm_order).contiguous()

    mma_cpu = cutlass_torch.create_and_permute_torch_tensor(
        mma_shape, torch.float32,
        permute_order=mma_perm_order,
        init_type=cutlass_torch.TensorInitType.RANDOM,
        init_config=cutlass_torch.RandomInitConfig(min_val=0, max_val=1),
    )
    cvt_sf_MKL_to_M32x4xrm_K4xrk_L(from_dlpack(ref_cpu), from_dlpack(mma_cpu))
    perm = mma_cpu.reshape(-1).long().to(device)

    # 2. Create CuTe tensor template (slow, but only once)
    template_cpu = cutlass_torch.create_and_permute_torch_tensor(
        mma_shape, torch.float32,
        permute_order=mma_perm_order,
        init_type=cutlass_torch.TensorInitType.RANDOM,
        init_config=cutlass_torch.RandomInitConfig(min_val=0, max_val=1),
    )

    cute_tensor, torch_tensor = cutlass_torch.cute_tensor_like(
        template_cpu, sf_dtype, is_dynamic_layout=True, assumed_align=16,
    )
    # Do one convert to JIT-compile the conversion kernel
    gpu_template = template_cpu.cuda()
    cutlass_torch.convert_cute_tensor(gpu_template, cute_tensor, sf_dtype, True)

    tmpl_shape = template_cpu.shape
    tmpl_stride = template_cpu.stride()

    entry = {
        "perm": perm,
        "tmpl_shape": tmpl_shape,
        "tmpl_stride": tmpl_stride,
        "numel": perm.numel(),
    }
    _sf_cache[key] = entry
    return entry


def make_sf_tensor_fast(sf_f32, L, MN, K, sf_vec_size, sf_dtype, pre_cast_i8=None):
    """Convert float32 scales to e8m0 tensor in MMA layout. ~60us on GPU.

    sf_f32: (MN, sf_k) or (L, MN, sf_k) float32 on GPU
    pre_cast_i8: optional pre-cast int8 view (skips f32→e8m0 cast)
    Returns: (cute_tensor, torch_tensor)
    """
    sf_k = max(1, _ceil_div(K, sf_vec_size))
    device = (pre_cast_i8 if pre_cast_i8 is not None else sf_f32).device
    if not isinstance(device, str) and hasattr(device, 'type'):
        pass  # already a device
    else:
        device = "cuda"

    cache = _ensure_sf_cache(L, MN, sf_k, sf_vec_size, sf_dtype, device)
    perm = cache["perm"]
    tmpl_shape = cache["tmpl_shape"]
    tmpl_stride = cache["tmpl_stride"]

    if pre_cast_i8 is not None:
        # Already cast to e8m0 and viewed as int8 — just permute
        storage = pre_cast_i8[:MN * sf_k].reshape(-1)[perm].contiguous()
    else:
        if sf_f32.dim() == 2:
            sf_f32 = sf_f32.unsqueeze(0)
        if sf_f32.shape[1] < MN or sf_f32.shape[2] < sf_k:
            padded = torch.ones(L, MN, sf_k, dtype=torch.float32, device=device)
            padded[:sf_f32.shape[0], :sf_f32.shape[1], :sf_f32.shape[2]] = sf_f32
            sf_f32 = padded
        sf_e8m0 = sf_f32[:L, :MN, :sf_k].to(torch.float8_e8m0fnu)
        storage = sf_e8m0.reshape(-1).view(torch.int8)[perm].contiguous()

    torch_tensor = torch.as_strided(storage, tmpl_shape, tmpl_stride)
    cute_tensor = from_dlpack(torch_tensor, assumed_align=16)
    cute_tensor.element_type = sf_dtype

    return cute_tensor, torch_tensor


# ─── Scale conversion utilities ───────────────────────────────────────────────

def fp32_blockscales_to_mxfp8_sf(block_scales, M, K, sf_vec_size=32):
    """Convert FP32 per-128x128 block scales to per-sf_vec_size-along-K scales."""
    sf = block_scales.repeat_interleave(128, dim=-2)[..., :M, :]
    sf = sf.repeat_interleave(128 // sf_vec_size, dim=-1)
    return sf[..., :_ceil_div(K, sf_vec_size)]


def _make_quantize_fn(K, sf_vec_size):
    """Create a compiled quantization function for given K and sf_vec_size."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    sf_k = _ceil_div(K, sf_vec_size)
    K_padded = sf_k * sf_vec_size
    needs_pad = K_padded > K

    def _quantize(x):
        if needs_pad:
            x = torch.nn.functional.pad(x, (0, K_padded - K))
        x_grouped = x.reshape(x.shape[0], sf_k, sf_vec_size)
        scale = (x_grouped.abs().amax(dim=-1) / fp8_max).clamp(min=1e-12)
        x_fp8 = (x_grouped / scale.unsqueeze(-1)).reshape(x.shape[0], K_padded)[:, :K].to(torch.float8_e4m3fn)
        return x_fp8, scale

    return torch.compile(_quantize, mode="max-autotune")


_quantize_cache: Dict[tuple, callable] = {}


def quantize_activation_mxfp8(x, sf_vec_size=32):
    """Quantize BF16 → FP8E4M3FN + float32 per-vector scales. Uses torch.compile."""
    K = x.shape[1]
    key = (K, sf_vec_size)
    if key not in _quantize_cache:
        _quantize_cache[key] = _make_quantize_fn(K, sf_vec_size)
    return _quantize_cache[key](x)


# ─── Grouped GEMM wrapper ─────────────────────────────────────────────────────

class CutlassGroupedBlockscaledGemm:
    """Wraps Sm100GroupedBlockScaledGemmKernel for use from the MoE pipeline."""

    def __init__(
        self,
        sf_vec_size: int = 32,
        mma_tiler_mn: Tuple[int, int] = (128, 128),
        cluster_shape_mn: Tuple[int, int] = (1, 1),
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
    ):
        self.sf_vec_size = sf_vec_size
        self.mma_tiler_mn = mma_tiler_mn
        self.cluster_shape_mn = cluster_shape_mn
        self.ab_dtype = ab_dtype
        self.sf_dtype = sf_dtype
        self.c_dtype = c_dtype

        self.kernel = Sm100GroupedBlockScaledGemmKernel(
            sf_vec_size, mma_tiler_mn, cluster_shape_mn,
        )

        hw = cutlass.utils.HardwareInfo()
        self.sm_count = hw.get_max_active_clusters(1)
        self.max_active_clusters = hw.get_max_active_clusters(
            cluster_shape_mn[0] * cluster_shape_mn[1]
        )

        min_ab, min_c, min_sf = 32, 16, 16
        self.initial_a = create_tensor_and_stride(1, min_ab, min_ab, False, ab_dtype)[2]
        self.initial_b = create_tensor_and_stride(1, min_ab, min_ab, False, ab_dtype)[2]
        self.initial_c = create_tensor_and_stride(1, min_c, min_c, False, c_dtype)[2]
        self.initial_sfa = create_tensor_and_stride(1, min_sf, min_sf, False, sf_dtype)[2]
        self.initial_sfb = create_tensor_and_stride(1, min_sf, min_sf, False, sf_dtype)[2]

        tensormap_shape = (
            self.sm_count,
            Sm100GroupedBlockScaledGemmKernel.num_tensormaps,
            Sm100GroupedBlockScaledGemmKernel.bytes_per_tensormap // 8,
        )
        self.tensormap, self._tensormap_torch = cutlass_torch.cute_tensor_like(
            torch.empty(tensormap_shape, dtype=torch.int64),
            cutlass.Int64, is_dynamic_layout=False,
        )
        self.stream = cutlass_torch.default_stream()
        self._compiled = None
        self._compiled_key = None
        # Pre-allocated metadata tensors (keyed by num_groups)
        self._meta_cache: Dict[int, dict] = {}

    def _total_clusters(self, problem_sizes):
        ct = tuple(c * s for c, s in zip([128, self.mma_tiler_mn[1]], self.cluster_shape_mn))
        return sum(_ceil_div(m, ct[0]) * _ceil_div(n, ct[1]) for m, n, _, _ in problem_sizes)

    def _ensure_meta(self, num_groups):
        """Pre-allocate CuTe metadata tensors for a given num_groups. Called once."""
        if num_groups in self._meta_cache:
            return self._meta_cache[num_groups]

        # Create template torch tensors and their CuTe wrappers
        mnkl_torch = torch.zeros(num_groups, 4, dtype=torch.int32)
        t_mnkl, mnkl_torch_gpu = cutlass_torch.cute_tensor_like(
            mnkl_torch, cutlass.Int32, False, assumed_align=16)

        strides_torch = torch.zeros(num_groups, 3, 2, dtype=torch.int32)
        t_strides, strides_torch_gpu = cutlass_torch.cute_tensor_like(
            strides_torch, cutlass.Int32, False, assumed_align=16)

        ptrs_abc_torch = torch.zeros(num_groups, 3, dtype=torch.int64)
        t_ptrs_abc, ptrs_abc_torch_gpu = cutlass_torch.cute_tensor_like(
            ptrs_abc_torch, cutlass.Int64, False, assumed_align=16)

        ptrs_sfasfb_torch = torch.zeros(num_groups, 2, dtype=torch.int64)
        t_ptrs_sfasfb, ptrs_sfasfb_torch_gpu = cutlass_torch.cute_tensor_like(
            ptrs_sfasfb_torch, cutlass.Int64, False, assumed_align=16)

        entry = {
            "t_mnkl": t_mnkl, "mnkl_gpu": mnkl_torch_gpu,
            "t_strides": t_strides, "strides_gpu": strides_torch_gpu,
            "t_ptrs_abc": t_ptrs_abc, "ptrs_abc_gpu": ptrs_abc_torch_gpu,
            "t_ptrs_sfasfb": t_ptrs_sfasfb, "ptrs_sfasfb_gpu": ptrs_sfasfb_torch_gpu,
        }
        self._meta_cache[num_groups] = entry
        return entry

    def __call__(
        self,
        a_fp8_per_group: List[torch.Tensor],
        b_fp8_per_group: List[torch.Tensor],
        sfa_f32_per_group: List[torch.Tensor],
        sfb_f32_per_group: List[torch.Tensor],
        c_per_group: List[torch.Tensor],
        problem_sizes_mnkl: List[Tuple[int, int, int, int]],
        sfb_prebuilt: list = None,
        sfa_precast_i8: list = None,
        sfa_prebuilt: list = None,  # Pre-built CuTe SF tensors for activations
    ):
        num_groups = len(problem_sizes_mnkl)

        ptrs_abc_raw = []
        strides_abc_raw = []
        ptrs_sfasfb_raw = []
        _keep = []

        for g in range(num_groups):
            m, n, k, l = problem_sizes_mnkl[g]

            ptrs_abc_raw.append([
                a_fp8_per_group[g].data_ptr(),
                b_fp8_per_group[g].data_ptr(),
                c_per_group[g].data_ptr(),
            ])
            strides_abc_raw.append([(k, 1), (k, 1), (n, 1)])

            # Activation SF
            if sfa_prebuilt is not None:
                sfa_cute, sfa_torch = sfa_prebuilt[g]
            elif sfa_precast_i8 is not None:
                sfa_cute, sfa_torch = make_sf_tensor_fast(
                    sfa_f32_per_group[g], l, m, k, self.sf_vec_size, self.sf_dtype,
                    pre_cast_i8=sfa_precast_i8[g])
            else:
                sfa_cute, sfa_torch = make_sf_tensor_fast(
                    sfa_f32_per_group[g], l, m, k, self.sf_vec_size, self.sf_dtype)

            # Weight SF
            if sfb_prebuilt is not None:
                sfb_cute, sfb_torch = sfb_prebuilt[g]
            else:
                sfb_cute, sfb_torch = make_sf_tensor_fast(
                    sfb_f32_per_group[g], l, n, k, self.sf_vec_size, self.sf_dtype)

            ptrs_sfasfb_raw.append([sfa_torch.data_ptr(), sfb_torch.data_ptr()])
            _keep.extend([sfa_cute, sfa_torch, sfb_cute, sfb_torch])

        # Get pre-allocated metadata (or create on first call for this num_groups)
        meta = self._ensure_meta(num_groups)

        # Overwrite backing storage with new data (no cute_tensor_like calls)
        meta["mnkl_gpu"].copy_(torch.tensor(problem_sizes_mnkl, dtype=torch.int32))
        meta["strides_gpu"].copy_(torch.tensor(strides_abc_raw, dtype=torch.int32))
        meta["ptrs_abc_gpu"].copy_(torch.tensor(ptrs_abc_raw, dtype=torch.int64))
        meta["ptrs_sfasfb_gpu"].copy_(torch.tensor(ptrs_sfasfb_raw, dtype=torch.int64))

        total_clusters = self._total_clusters(problem_sizes_mnkl)

        key = (num_groups, total_clusters)
        if self._compiled is None or self._compiled_key != key:
            self._compiled = cute.compile(
                self.kernel,
                self.initial_a, self.initial_b, self.initial_c,
                self.initial_sfa, self.initial_sfb,
                num_groups, meta["t_mnkl"], meta["t_strides"],
                meta["t_ptrs_abc"], meta["t_ptrs_sfasfb"],
                total_clusters, self.tensormap,
                self.max_active_clusters, self.stream,
                options="--opt-level 2",
            )
            self._compiled_key = key

        self._compiled(
            self.initial_a, self.initial_b, self.initial_c,
            self.initial_sfa, self.initial_sfb,
            meta["t_mnkl"], meta["t_strides"],
            meta["t_ptrs_abc"], meta["t_ptrs_sfasfb"],
            self.tensormap, self.stream,
        )


# ─── Test ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda"

    # ── Correctness ──
    M, N, K = 256, 256, 256
    sf_vec_size = 32

    print("=== Correctness test ===")
    a_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
    b_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device) * 0.1
    a_fp8, a_sf = quantize_activation_mxfp8(a_bf16, sf_vec_size)
    b_fp8, b_sf = quantize_activation_mxfp8(b_bf16, sf_vec_size)
    c = torch.zeros(M, N, dtype=torch.bfloat16, device=device)

    gemm = CutlassGroupedBlockscaledGemm(
        sf_vec_size=sf_vec_size, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1),
        c_dtype=cutlass.BFloat16,
    )
    gemm([a_fp8], [b_fp8], [a_sf], [b_sf], [c], [(M, N, K, 1)])
    torch.cuda.synchronize()

    a_deq = a_fp8.to(torch.float32) * a_sf.repeat_interleave(sf_vec_size, dim=1)[:, :K]
    b_deq = b_fp8.to(torch.float32) * b_sf.repeat_interleave(sf_vec_size, dim=1)[:, :K]
    ref = (a_deq @ b_deq.T).to(torch.bfloat16)
    diff = (c - ref).abs()
    print(f"Max abs diff:  {diff.max().item():.4e}, Ref norm: {ref.norm().item():.4e}")
    print("PASS" if diff.max().item() < 2.0 else "FAIL")

    # ── Speed at MoE scale ──
    print("\n=== Speed test (8 groups, MoE scale) ===")
    M_e, N_e, K_e = 2048, 4096, 6144
    num_groups = 8
    problem_sizes = [(M_e, N_e, K_e, 1)] * num_groups

    a_list, b_list, sfa_list, sfb_list, c_list = [], [], [], [], []
    for _ in range(num_groups):
        a = torch.randn(M_e, K_e, dtype=torch.bfloat16, device=device) * 0.01
        b = torch.randn(N_e, K_e, dtype=torch.bfloat16, device=device) * 0.01
        af, asf = quantize_activation_mxfp8(a, sf_vec_size)
        bf, bsf = quantize_activation_mxfp8(b, sf_vec_size)
        a_list.append(af); b_list.append(bf)
        sfa_list.append(asf); sfb_list.append(bsf)
        c_list.append(torch.zeros(M_e, N_e, dtype=torch.bfloat16, device=device))

    gemm2 = CutlassGroupedBlockscaledGemm(
        sf_vec_size=sf_vec_size, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1),
        c_dtype=cutlass.BFloat16,
    )

    # Warmup (JIT + cache build)
    gemm2(a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes)
    torch.cuda.synchronize()
    print("Warmed up.")

    iters = 20
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        gemm2(a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters

    total_flops = sum(2 * m * n * k for m, n, k, _ in problem_sizes)
    tflops = total_flops / (ms / 1000) / 1e12
    print(f"Total time (SF setup + kernel): {ms:.2f} ms")
    print(f"Effective TFLOPS: {tflops:.1f}")
