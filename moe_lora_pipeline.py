"""
Fused MoE + LoRA pipeline for Blackwell (SM100)

Pipeline:
  Step 0: Permute — sort tokens by (expert, lora_id), build grouped GEMM + LoRA metadata
  Step 1: GEMM1 (FP8 blockscaled grouped GEMM) — gate_up = permuted_h @ w1.T
  Step 2: LoRA1 (BF16 grouped matmul) — gate_up += permuted_h @ lora_a.T @ lora_b.T
  Step 3: SwiGLU activation — intermediate = silu(gate) * up
  Step 4: GEMM2 (FP8 blockscaled grouped GEMM) — down = intermediate @ w2.T
  Step 5: LoRA2 (BF16 grouped matmul) — down += intermediate @ lora_a.T @ lora_b.T
  Step 6: Weighted unpermute — output[orig_idx] += topk_weight * down
"""

import math
import torch
import torch.nn.functional as F

# ─── Config ────────────────────────────────────────────────────────────────────

NUM_TOKENS = 2 ** 18
EP_RANK = 1
EP_SIZE = 32
LORA_RANK = 16
MAX_LORAS = 8

HIDDEN_SIZE = 6144
TOP_K = 8
MOE_INTERMEDIATE_SIZE = 2048
GLOBAL_EXPERTS = 256
LOCAL_EXPERTS = GLOBAL_EXPERTS // EP_SIZE

USE_CUTLASS = True


# ─── CUTLASS GEMM setup ───────────────────────────────────────────────────────

_cutlass_gemm1 = None
_cutlass_gemm2 = None
_w1_sf_converted = None
_w2_sf_converted = None
_w1_fp8_flat = None
_w2_fp8_flat = None
_w1_sf_cute = None
_w2_sf_cute = None


def _init_cutlass_gemms():
    global _cutlass_gemm1, _cutlass_gemm2
    if _cutlass_gemm1 is not None:
        return
    from cutlass_gemm_wrapper import CutlassGroupedBlockscaledGemm
    _cutlass_gemm1 = CutlassGroupedBlockscaledGemm(
        sf_vec_size=32, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1))
    _cutlass_gemm2 = CutlassGroupedBlockscaledGemm(
        sf_vec_size=32, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1))


def preprocess_weights(w1, q1, w2, q2):
    global _w1_sf_converted, _w2_sf_converted, _w1_fp8_flat, _w2_fp8_flat
    global _w1_sf_cute, _w2_sf_cute
    from cutlass_gemm_wrapper import fp32_blockscales_to_mxfp8_sf, make_sf_tensor_fast
    import cutlass

    num_experts = w1.shape[0]
    INTER = w1.shape[2]
    HIDDEN = w1.shape[3]

    _w1_sf_converted, _w1_fp8_flat, _w1_sf_cute = [], [], []
    for e in range(num_experts):
        q1_e = q1[e].reshape(-1, q1.shape[-1])
        sf = fp32_blockscales_to_mxfp8_sf(q1_e, 2 * INTER, HIDDEN, 32)
        _w1_sf_converted.append(sf)
        _w1_fp8_flat.append(w1[e].reshape(-1, HIDDEN).contiguous())
        sf_cute, sf_torch = make_sf_tensor_fast(sf, 1, 2 * INTER, HIDDEN, 32, cutlass.Float8E8M0FNU)
        _w1_sf_cute.append((sf_cute, sf_torch))

    _w2_sf_converted, _w2_fp8_flat, _w2_sf_cute = [], [], []
    for e in range(num_experts):
        sf = fp32_blockscales_to_mxfp8_sf(q2[e], HIDDEN, INTER, 32)
        _w2_sf_converted.append(sf)
        _w2_fp8_flat.append(w2[e].contiguous())
        sf_cute, sf_torch = make_sf_tensor_fast(sf, 1, HIDDEN, INTER, 32, cutlass.Float8E8M0FNU)
        _w2_sf_cute.append((sf_cute, sf_torch))


# ─── Step 0: Permutation + LoRA grouping (fused) ─────────────────────────────

def moe_permute(hidden_states, topk_ids, topk_weights, lora_ids, num_experts):
    """Sort by expert_id, compute expert offsets AND LoRA grouping in one pass.

    Instead of sorting by expert_id then separately computing LoRA groups,
    we sort by (expert_id * (MAX_LORAS+1) + lora_id_shifted) to get both
    expert contiguity AND within-expert lora grouping from a single argsort.

    lora_id is shifted by +1 so that -1 (no lora) becomes 0 and sorts first
    within each expert group. This means non-LoRA tokens come first per expert.
    """
    N, K = topk_ids.shape
    device = topk_ids.device

    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    flat_token_idx = torch.arange(N, device=device).unsqueeze(1).expand(N, K).reshape(-1)

    valid = flat_ids >= 0
    v_ids = flat_ids[valid]
    v_weights = flat_weights[valid]
    v_tok = flat_token_idx[valid]
    v_lora = lora_ids[v_tok]

    # Sort by (expert_id, lora_id_shifted) compound key
    # lora_id_shifted: -1 -> 0, 0 -> 1, ..., 7 -> 8
    lora_shifted = v_lora.long() + 1  # 0 = no lora, 1..MAX_LORAS = active lora
    compound_key = v_ids.long() * (MAX_LORAS + 1) + lora_shifted
    order = compound_key.argsort(stable=True)

    sorted_expert_ids = v_ids[order]
    sorted_lora_shifted = lora_shifted[order]

    # Expert offsets (same as before)
    expert_offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device=device)
    expert_offsets.scatter_add_(0, sorted_expert_ids.to(torch.int64) + 1,
                                torch.ones_like(sorted_expert_ids, dtype=torch.int64))
    expert_offsets = expert_offsets.cumsum(0)

    # LoRA grouping: tokens are now sorted by (expert, lora), so we can
    # extract group info directly from the sorted compound keys
    sorted_lora_ids = sorted_lora_shifted - 1  # back to -1..MAX_LORAS-1
    active_lora = sorted_lora_ids >= 0
    active_idx = active_lora.nonzero(as_tuple=True)[0]

    lora_info = None
    if active_idx.numel() > 0:
        # The active tokens are already sorted by (expert, lora_id).
        # Compute pair keys for the active subset.
        active_expert_ids = torch.bucketize(active_idx, expert_offsets[1:], right=True)
        active_lora_ids = sorted_lora_ids[active_idx]
        pair_keys = active_expert_ids.long() * MAX_LORAS + active_lora_ids.long()

        unique_keys, inverse = pair_keys.unique(return_inverse=True)
        num_groups = unique_keys.shape[0]

        # Since tokens are already sorted by (expert, lora), consecutive tokens
        # belong to the same group. Position within group is just the offset
        # from the group start.
        group_counts = torch.zeros(num_groups, dtype=torch.int64, device=device)
        group_counts.scatter_add_(0, inverse, torch.ones_like(inverse))
        max_m = group_counts.max().item()

        # Positions: since sorted, groups are contiguous.
        # pos[i] = i - group_start[group_of_i]
        group_offsets = torch.zeros(num_groups, dtype=torch.int64, device=device)
        group_offsets[1:] = group_counts[:-1].cumsum(0)
        pos_in_group = torch.arange(active_idx.numel(), device=device) - group_offsets[inverse]

        expert_ids = (unique_keys // MAX_LORAS).long()
        lora_ids_grouped = (unique_keys % MAX_LORAS).long()

        # Token-level expert/lora ids for Triton kernel
        token_eids = active_expert_ids.to(torch.int32)
        token_lids = active_lora_ids.to(torch.int32)

        # Cumulative offsets for F.grouped_mm (end of each group)
        offs = group_counts.cumsum(0).to(torch.int32)

        lora_info = {
            "active_idx": active_idx,
            "inverse": inverse,
            "pos": pos_in_group,
            "expert_ids": expert_ids,
            "lora_ids": lora_ids_grouped,
            "token_eids": token_eids,
            "token_lids": token_lids,
            "offs": offs,
            "G": num_groups,
            "max_m": max_m,
        }

    offsets_cpu = expert_offsets.cpu().tolist()

    return (
        hidden_states[v_tok[order]],
        v_weights[order],
        sorted_lora_ids,
        v_tok[order],
        expert_offsets,
        offsets_cpu,
        lora_info,
    )


# ─── Step 1: GEMM1 ────────────────────────────────────────────────────────────

def gemm1_blockscaled_ref(permuted_h, w1, q1, expert_offsets, gate_up):
    for e in range(w1.shape[0]):
        s, t = expert_offsets[e].item(), expert_offsets[e + 1].item()
        if s == t:
            continue
        w1_e = _dequantize_fp8_block(w1[e], q1[e])
        w1_flat = w1_e.reshape(-1, w1_e.shape[-1])
        gate_up[s:t] = (permuted_h[s:t].float() @ w1_flat.T).to(torch.bfloat16)
    return gate_up


def _batch_sf_convert(sf_e8m0_i8, offsets_cpu, K, sf_vec=32):
    """Batch-convert per-expert activation SFs to MMA layout.

    Instead of 8 separate make_sf_tensor_fast calls, pads all experts to
    max_m and does one batched permutation.

    Returns: list of (cute_tensor, torch_tensor) per active expert.
    """
    from cutlass_gemm_wrapper import _ensure_sf_cache, _ceil_div
    from cutlass.cute.runtime import from_dlpack
    import cutlass

    sf_k = _ceil_div(K, sf_vec)
    device = sf_e8m0_i8.device

    # Compute expert sizes and max
    active_experts = []
    for e, (s, t) in enumerate(zip(offsets_cpu[:-1], offsets_cpu[1:])):
        if s != t:
            active_experts.append((e, s, t, t - s))

    if not active_experts:
        return []

    max_m = max(sz for _, _, _, sz in active_experts)
    num_active = len(active_experts)

    # Ensure perm cache for max_m
    cache = _ensure_sf_cache(1, max_m, sf_k, sf_vec, cutlass.Float8E8M0FNU, device)
    perm = cache["perm"]
    tmpl_shape = cache["tmpl_shape"]
    tmpl_stride = cache["tmpl_stride"]

    # Pad all experts to max_m and stack into (num_active, max_m * sf_k)
    padded = torch.zeros(num_active, max_m * sf_k, dtype=torch.int8, device=device)
    for i, (e, s, t, sz) in enumerate(active_experts):
        n = sz * sf_k
        padded[i, :n] = sf_e8m0_i8[s:s + sz].reshape(-1)

    # Batch permute — one GPU kernel for all experts
    all_permuted = padded[:, perm]  # (num_active, perm_size)

    # Create CuTe wrappers (fast — from_dlpack is ~5us each)
    results = []
    for i in range(num_active):
        storage = all_permuted[i].contiguous()
        tt = torch.as_strided(storage, tmpl_shape, tmpl_stride)
        ct = from_dlpack(tt, assumed_align=16)
        ct.element_type = cutlass.Float8E8M0FNU
        results.append((ct, tt))

    return results


def gemm1_blockscaled_cutlass(permuted_h, w1, expert_offsets, gate_up, offsets_cpu=None):
    from cutlass_gemm_wrapper import quantize_activation_mxfp8

    INTER = w1.shape[2]
    HIDDEN = w1.shape[3]

    h_fp8_all, h_sf_all = quantize_activation_mxfp8(permuted_h, 32)
    h_sf_e8m0 = h_sf_all.to(torch.float8_e8m0fnu).view(torch.int8)

    if offsets_cpu is None:
        offsets_cpu = expert_offsets.cpu().tolist()

    # Batch SF conversion — one GPU kernel instead of 8
    sfa_cute_list = _batch_sf_convert(h_sf_e8m0, offsets_cpu, HIDDEN)

    a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes = [], [], [], [], [], []
    sfb_prebuilt, sfa_prebuilt = [], []

    idx = 0
    for e, (s, t) in enumerate(zip(offsets_cpu[:-1], offsets_cpu[1:])):
        if s == t:
            continue
        a_list.append(h_fp8_all[s:t])
        b_list.append(_w1_fp8_flat[e])
        sfa_list.append(h_sf_all[s:t])  # not used when sfa_prebuilt is set
        sfb_list.append(_w1_sf_converted[e])
        sfb_prebuilt.append(_w1_sf_cute[e])
        sfa_prebuilt.append(sfa_cute_list[idx])
        c_list.append(gate_up[s:t])
        problem_sizes.append((t - s, 2 * INTER, HIDDEN, 1))
        idx += 1

    if problem_sizes:
        _cutlass_gemm1(a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes,
                       sfb_prebuilt=sfb_prebuilt, sfa_prebuilt=sfa_prebuilt)
    return gate_up


# ─── Step 2: LoRA1 ────────────────────────────────────────────────────────────

@torch.compile(mode="max-autotune")
def _pad_input(input_tensor, active_idx, inverse, pos_in_group, G, max_m):
    DIM = input_tensor.shape[-1]
    padded = torch.zeros(G, max_m, DIM, dtype=input_tensor.dtype, device=input_tensor.device)
    padded[inverse, pos_in_group] = input_tensor[active_idx]
    return padded


@torch.compile(mode="max-autotune")
def _scatter_add_2slice(output, active_idx, delta1, delta2, inv, pos, split):
    output[active_idx, :split] += delta1[inv, pos]
    output[active_idx, split:] += delta2[inv, pos]
    return output


@torch.compile(mode="max-autotune")
def _scatter_gate_up(gate_up, ai, delta_gate, delta_up, INTER):
    gate_up[ai, :INTER] += delta_gate
    gate_up[ai, INTER:] += delta_up
    return gate_up


def lora1_grouped(permuted_h, gate_up, lora_info, w1_lora_a, w1_lora_b):
    """LoRA1 via F.grouped_mm with jagged offsets — no padding needed."""
    if lora_info is None:
        return

    INTER = w1_lora_b.shape[3]
    RANK = w1_lora_a.shape[3]
    ai = lora_info["active_idx"]
    eids = lora_info["expert_ids"]
    lids = lora_info["lora_ids"]
    offs = lora_info["offs"]

    h_active = permuted_h[ai]

    # Combined gate+up pass A weights
    wa_gate = w1_lora_a[lids, eids, 0]
    wa_up = w1_lora_a[lids, eids, 1]
    wa = torch.cat([wa_gate, wa_up], dim=1).permute(0, 2, 1).contiguous()

    tmp = F.grouped_mm(h_active, wa, offs=offs)

    wb_gate = w1_lora_b[lids, eids, 0].permute(0, 2, 1).contiguous()
    wb_up = w1_lora_b[lids, eids, 1].permute(0, 2, 1).contiguous()

    delta_gate = F.grouped_mm(tmp[:, :RANK].contiguous(), wb_gate, offs=offs)
    delta_up = F.grouped_mm(tmp[:, RANK:].contiguous(), wb_up, offs=offs)

    _scatter_gate_up(gate_up, ai, delta_gate, delta_up, INTER)


# ─── Step 3: SwiGLU ───────────────────────────────────────────────────────────

def swiglu(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


_swiglu_quantize_cache = {}

def _make_swiglu_quantize(K, sf_vec_size):
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    sf_k = (K + sf_vec_size - 1) // sf_vec_size

    @torch.compile(mode="reduce-overhead")
    def _fused(gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        intermediate = F.silu(gate) * up
        x_grouped = intermediate.reshape(intermediate.shape[0], sf_k, sf_vec_size)
        scale = (x_grouped.abs().amax(dim=-1) / fp8_max).clamp(min=1e-12)
        x_fp8 = (x_grouped / scale.unsqueeze(-1)).reshape(intermediate.shape).to(torch.float8_e4m3fn)
        return x_fp8, scale, intermediate.clone()
    return _fused

def swiglu_and_quantize(gate_up, K, sf_vec_size=32):
    key = (K, sf_vec_size)
    if key not in _swiglu_quantize_cache:
        _swiglu_quantize_cache[key] = _make_swiglu_quantize(K, sf_vec_size)
    return _swiglu_quantize_cache[key](gate_up)


# ─── Step 4: GEMM2 ────────────────────────────────────────────────────────────

def gemm2_blockscaled_ref(intermediate, w2, q2, expert_offsets, down):
    for e in range(w2.shape[0]):
        s, t = expert_offsets[e].item(), expert_offsets[e + 1].item()
        if s == t:
            continue
        w2_e = _dequantize_fp8_block(w2[e], q2[e])
        down[s:t] = (intermediate[s:t].float() @ w2_e.T).to(torch.bfloat16)
    return down


def gemm2_blockscaled_cutlass_preq(inter_fp8_all, inter_sf_all, w2, expert_offsets, down, offsets_cpu=None):
    HIDDEN = w2.shape[1]
    INTER = w2.shape[2]

    inter_sf_e8m0 = inter_sf_all.to(torch.float8_e8m0fnu).view(torch.int8)

    if offsets_cpu is None:
        offsets_cpu = expert_offsets.cpu().tolist()

    # Batch SF conversion
    sfa_cute_list = _batch_sf_convert(inter_sf_e8m0, offsets_cpu, INTER)

    a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes = [], [], [], [], [], []
    sfb_prebuilt, sfa_prebuilt = [], []

    idx = 0
    for e, (s, t) in enumerate(zip(offsets_cpu[:-1], offsets_cpu[1:])):
        if s == t:
            continue
        a_list.append(inter_fp8_all[s:t])
        b_list.append(_w2_fp8_flat[e])
        sfa_list.append(inter_sf_all[s:t])
        sfb_list.append(_w2_sf_converted[e])
        sfb_prebuilt.append(_w2_sf_cute[e])
        sfa_prebuilt.append(sfa_cute_list[idx])
        c_list.append(down[s:t])
        problem_sizes.append((t - s, HIDDEN, INTER, 1))
        idx += 1

    if problem_sizes:
        _cutlass_gemm2(a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes,
                       sfb_prebuilt=sfb_prebuilt, sfa_prebuilt=sfa_prebuilt)
    return down


# ─── Step 5: LoRA2 ────────────────────────────────────────────────────────────

def lora2_grouped(intermediate, down, lora_info, w2_lora_a, w2_lora_b):
    """LoRA2 via F.grouped_mm with jagged offsets."""
    if lora_info is None:
        return

    ai = lora_info["active_idx"]
    eids = lora_info["expert_ids"]
    lids = lora_info["lora_ids"]
    G = lora_info["G"]
    offs = lora_info["offs"]

    inter_active = intermediate[ai]  # (N_active, INTER)

    # w2_lora_a: (MAX_LORAS, LOCAL_EXPERTS, RANK, INTER) -> (G, INTER, RANK)
    wa = w2_lora_a[lids, eids].permute(0, 2, 1).contiguous()  # (G, INTER, RANK)
    # w2_lora_b: (MAX_LORAS, LOCAL_EXPERTS, HIDDEN, RANK) -> (G, RANK, HIDDEN)
    wb = w2_lora_b[lids, eids].permute(0, 2, 1).contiguous()  # (G, RANK, HIDDEN)

    tmp = F.grouped_mm(inter_active, wa, offs=offs)
    delta = F.grouped_mm(tmp, wb, offs=offs)

    _scatter_add_1d(down, ai, delta)


@torch.compile(mode="max-autotune")
def _scatter_add_1d(output, idx, delta):
    output[idx] += delta
    return output


# ─── Step 6: Weighted unpermute ───────────────────────────────────────────────

def weighted_unpermute(down, permuted_weights, token_indices, output):
    from fused_kernels import fused_weighted_unpermute
    fused_weighted_unpermute(down, permuted_weights, token_indices, output)


# ─── Utility ──────────────────────────────────────────────────────────────────

def _dequantize_fp8_block(w_fp8, scales, block_size=128):
    shape = w_fp8.shape
    *batch, M, K = shape
    w = w_fp8.to(torch.bfloat16).reshape(*batch, M // block_size, block_size,
                                          K // block_size, block_size)
    s = scales.reshape(*batch, M // block_size, 1, K // block_size, 1)
    return (w * s).reshape(shape)


# ─── Full pipeline ────────────────────────────────────────────────────────────

_aux_stream = None

def fused_moe_lora_forward(
    hidden_states, topk_ids, topk_weights,
    w1, w2, q1, q2, output,
    lora_ids, w1_lora_a, w1_lora_b, w2_lora_a, w2_lora_b,
    workspace_gate_up, workspace_down,
    use_cutlass=USE_CUTLASS,
):
    global _aux_stream
    if _aux_stream is None:
        _aux_stream = torch.cuda.Stream()

    # Overlap output.zero_() with permutation
    main_event = torch.cuda.Event()
    main_event.record()
    with torch.cuda.stream(_aux_stream):
        _aux_stream.wait_event(main_event)
        output.zero_()

    # Step 0: Permute + LoRA grouping (fused — single argsort)
    permuted_h, permuted_weights, permuted_lora_ids, token_indices, \
        expert_offsets, offsets_cpu, lora_info = (
        moe_permute(hidden_states, topk_ids, topk_weights, lora_ids, LOCAL_EXPERTS)
    )
    total = permuted_h.shape[0]

    # Step 1: GEMM1
    gate_up = workspace_gate_up[:total]
    if use_cutlass:
        gemm1_blockscaled_cutlass(permuted_h, w1, expert_offsets, gate_up, offsets_cpu)
    else:
        gemm1_blockscaled_ref(permuted_h, w1, q1, expert_offsets, gate_up)

    # Step 2: LoRA1
    lora1_grouped(permuted_h, gate_up, lora_info, w1_lora_a, w1_lora_b)

    # Step 3: SwiGLU (fused with GEMM2 input quantization when using CUTLASS)
    if use_cutlass:
        torch.compiler.cudagraph_mark_step_begin()
        inter_fp8, inter_sf, intermediate = swiglu_and_quantize(gate_up, MOE_INTERMEDIATE_SIZE, 32)
    else:
        intermediate = swiglu(gate_up)

    # Step 4: GEMM2
    down = workspace_down[:total]
    if use_cutlass:
        gemm2_blockscaled_cutlass_preq(inter_fp8, inter_sf, w2, expert_offsets, down, offsets_cpu)
    else:
        gemm2_blockscaled_ref(intermediate, w2, q2, expert_offsets, down)

    # Step 5: LoRA2
    lora2_grouped(intermediate, down, lora_info, w2_lora_a, w2_lora_b)

    # Step 6: Unpermute
    zero_event = _aux_stream.record_event()
    zero_event.wait()
    weighted_unpermute(down, permuted_weights, token_indices, output)
    return output


# ─── meow.py reference ───────────────────────────────────────────────────────

def meow_reference_forward(
    hidden_states, topk_ids, topk_weights,
    w1, w2, q1, q2, output,
    lora_ids, w1_lora_a, w1_lora_b, w2_lora_a, w2_lora_b,
):
    output.zero_()
    for expert_id in range(w1.shape[0]):
        mask = topk_ids == expert_id
        token_indices, k_indices = torch.where(mask)
        if len(token_indices) == 0:
            continue
        h = hidden_states[token_indices]
        weights = topk_weights[token_indices, k_indices]
        lids = lora_ids[token_indices]

        w1_e = _dequantize_fp8_block(w1[expert_id], q1[expert_id])
        gate = (h.float() @ w1_e[0].T).to(torch.bfloat16)
        up   = (h.float() @ w1_e[1].T).to(torch.bfloat16)

        for lid in lids.unique():
            if lid.item() < 0:
                continue
            m = lids == lid
            h_l = h[m]
            gate[m] += h_l @ w1_lora_a[lid, expert_id, 0].T @ w1_lora_b[lid, expert_id, 0].T
            up[m]   += h_l @ w1_lora_a[lid, expert_id, 1].T @ w1_lora_b[lid, expert_id, 1].T

        intermediate = F.silu(gate) * up

        w2_e = _dequantize_fp8_block(w2[expert_id], q2[expert_id])
        down = (intermediate.float() @ w2_e.T).to(torch.bfloat16)

        for lid in lids.unique():
            if lid.item() < 0:
                continue
            m = lids == lid
            down[m] += intermediate[m] @ w2_lora_a[lid, expert_id].T @ w2_lora_b[lid, expert_id].T

        output.index_add_(0, token_indices,
                          (weights.unsqueeze(1) * down).to(output.dtype))


# ─── Test harness ─────────────────────────────────────────────────────────────

def make_inputs(num_tokens, device="cuda"):
    torch.manual_seed(42)
    hidden_states = torch.randn(num_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    topk_ids = torch.randint(0, GLOBAL_EXPERTS, (num_tokens, TOP_K), dtype=torch.int32, device=device)
    expert_map = torch.full((GLOBAL_EXPERTS,), -1, dtype=torch.int32, device=device)
    for i in range(LOCAL_EXPERTS):
        expert_map[LOCAL_EXPERTS * EP_RANK + i] = i
    topk_ids = expert_map[topk_ids]

    topk_weights = torch.randn(num_tokens, TOP_K, dtype=torch.float32, device=device)
    w1 = (torch.randn(LOCAL_EXPERTS, 2, MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE,
                       dtype=torch.bfloat16, device=device) * 0.01).to(torch.float8_e4m3fn)
    w2 = (torch.randn(LOCAL_EXPERTS, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE,
                       dtype=torch.bfloat16, device=device) * 0.01).to(torch.float8_e4m3fn)
    q1 = torch.randn(LOCAL_EXPERTS, 2, MOE_INTERMEDIATE_SIZE // 128, HIDDEN_SIZE // 128,
                      dtype=torch.float32, device=device) / math.sqrt(HIDDEN_SIZE)
    q2 = torch.randn(LOCAL_EXPERTS, HIDDEN_SIZE // 128, MOE_INTERMEDIATE_SIZE // 128,
                      dtype=torch.float32, device=device) / math.sqrt(MOE_INTERMEDIATE_SIZE)

    lora_ids = torch.randint(-1, MAX_LORAS, (num_tokens,), dtype=torch.int32, device=device)
    w1_lora_a = torch.randn(MAX_LORAS, LOCAL_EXPERTS, 2, LORA_RANK, HIDDEN_SIZE,
                             dtype=torch.bfloat16, device=device) / math.sqrt(HIDDEN_SIZE)
    w1_lora_b = torch.randn(MAX_LORAS, LOCAL_EXPERTS, 2, MOE_INTERMEDIATE_SIZE, LORA_RANK,
                             dtype=torch.bfloat16, device=device) / math.sqrt(LORA_RANK)
    w2_lora_a = torch.randn(MAX_LORAS, LOCAL_EXPERTS, LORA_RANK, MOE_INTERMEDIATE_SIZE,
                             dtype=torch.bfloat16, device=device) / math.sqrt(MOE_INTERMEDIATE_SIZE)
    w2_lora_b = torch.randn(MAX_LORAS, LOCAL_EXPERTS, HIDDEN_SIZE, LORA_RANK,
                             dtype=torch.bfloat16, device=device) / math.sqrt(LORA_RANK)

    max_routed = num_tokens * TOP_K
    workspace_gate_up = torch.empty(max_routed, 2 * MOE_INTERMEDIATE_SIZE,
                                     dtype=torch.bfloat16, device=device)
    workspace_down = torch.empty(max_routed, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

    return dict(
        hidden_states=hidden_states, topk_ids=topk_ids, topk_weights=topk_weights,
        w1=w1, w2=w2, q1=q1, q2=q2, lora_ids=lora_ids,
        w1_lora_a=w1_lora_a, w1_lora_b=w1_lora_b,
        w2_lora_a=w2_lora_a, w2_lora_b=w2_lora_b,
        workspace_gate_up=workspace_gate_up, workspace_down=workspace_down,
    )


def time_fn(fn, *args, warmup=2, iters=5, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(*args, **kwargs)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


if __name__ == "__main__":
    device = "cuda"
    inputs = make_inputs(NUM_TOKENS)

    if USE_CUTLASS:
        print("Initializing CUTLASS kernels...")
        _init_cutlass_gemms()
        preprocess_weights(inputs["w1"], inputs["q1"], inputs["w2"], inputs["q2"])
        print("Done.")

    # ── Correctness ──
    print(f"\n=== Correctness: ours vs meow.py (N={NUM_TOKENS}) ===")

    output_meow = torch.zeros(NUM_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    meow_reference_forward(
        inputs["hidden_states"], inputs["topk_ids"], inputs["topk_weights"],
        inputs["w1"], inputs["w2"], inputs["q1"], inputs["q2"], output_meow,
        inputs["lora_ids"], inputs["w1_lora_a"], inputs["w1_lora_b"],
        inputs["w2_lora_a"], inputs["w2_lora_b"],
    )

    output_ours = torch.zeros(NUM_TOKENS, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    fused_moe_lora_forward(
        inputs["hidden_states"], inputs["topk_ids"], inputs["topk_weights"],
        inputs["w1"], inputs["w2"], inputs["q1"], inputs["q2"], output_ours,
        inputs["lora_ids"], inputs["w1_lora_a"], inputs["w1_lora_b"],
        inputs["w2_lora_a"], inputs["w2_lora_b"],
        inputs["workspace_gate_up"], inputs["workspace_down"],
    )

    routed = inputs["topk_ids"].sum(dim=1) != -TOP_K
    diff = (output_meow[routed] - output_ours[routed]).abs()
    print(f"  Routed tokens: {routed.sum().item()} / {NUM_TOKENS}")
    print(f"  Max abs diff:  {diff.max().item():.4e}")
    print(f"  Mean abs diff: {diff.mean().item():.4e}")
    print(f"  Meow norm:     {output_meow[routed].norm().item():.4e}")
    print(f"  Ours norm:     {output_ours[routed].norm().item():.4e}")

    # ── Timing ──
    print(f"\n=== Timing (N={NUM_TOKENS}) ===")

    def run_meow():
        meow_reference_forward(
            inputs["hidden_states"], inputs["topk_ids"], inputs["topk_weights"],
            inputs["w1"], inputs["w2"], inputs["q1"], inputs["q2"], output_meow,
            inputs["lora_ids"], inputs["w1_lora_a"], inputs["w1_lora_b"],
            inputs["w2_lora_a"], inputs["w2_lora_b"],
        )

    def run_ours():
        fused_moe_lora_forward(
            inputs["hidden_states"], inputs["topk_ids"], inputs["topk_weights"],
            inputs["w1"], inputs["w2"], inputs["q1"], inputs["q2"], output_ours,
            inputs["lora_ids"], inputs["w1_lora_a"], inputs["w1_lora_b"],
            inputs["w2_lora_a"], inputs["w2_lora_b"],
            inputs["workspace_gate_up"], inputs["workspace_down"],
        )

    t_meow = time_fn(run_meow, warmup=1, iters=3)
    t_ours = time_fn(run_ours, warmup=2, iters=5)
    print(f"  meow.py:  {t_meow:.1f} ms")
    print(f"  ours:     {t_ours:.1f} ms  ({t_meow/t_ours:.1f}x)")

    # ── Per-step profiling ──
    print(f"\n=== Per-step timing ===")
    permuted_h, permuted_weights, permuted_lora_ids, token_indices, \
        expert_offsets, offsets_cpu, lora_info = (
        moe_permute(inputs["hidden_states"], inputs["topk_ids"],
                     inputs["topk_weights"], inputs["lora_ids"], LOCAL_EXPERTS)
    )
    total = permuted_h.shape[0]
    gate_up = inputs["workspace_gate_up"][:total]
    down_ws = inputs["workspace_down"][:total]

    t0 = time_fn(moe_permute, inputs["hidden_states"], inputs["topk_ids"],
                 inputs["topk_weights"], inputs["lora_ids"], LOCAL_EXPERTS)
    print(f"  Step 0 (permute+grouping): {t0:.1f} ms")

    if USE_CUTLASS:
        t1 = time_fn(gemm1_blockscaled_cutlass, permuted_h, inputs["w1"],
                     expert_offsets, gate_up, offsets_cpu)
    else:
        t1 = time_fn(gemm1_blockscaled_ref, permuted_h, inputs["w1"],
                     inputs["q1"], expert_offsets, gate_up)
    print(f"  Step 1 (GEMM1):           {t1:.1f} ms")

    t2 = time_fn(lora1_grouped, permuted_h, gate_up, lora_info,
                 inputs["w1_lora_a"], inputs["w1_lora_b"])
    print(f"  Step 2 (LoRA1):           {t2:.1f} ms")

    intermediate = swiglu(gate_up)
    t3 = time_fn(swiglu, gate_up)
    print(f"  Step 3 (SwiGLU):          {t3:.1f} ms")

    if USE_CUTLASS:
        def _gemm2_step():
            torch.compiler.cudagraph_mark_step_begin()
            fp8, sf, inter = swiglu_and_quantize(gate_up, MOE_INTERMEDIATE_SIZE, 32)
            gemm2_blockscaled_cutlass_preq(fp8, sf, inputs["w2"], expert_offsets, down_ws, offsets_cpu)
        t4 = time_fn(_gemm2_step)
    else:
        t4 = time_fn(gemm2_blockscaled_ref, intermediate, inputs["w2"],
                     inputs["q2"], expert_offsets, down_ws)
    print(f"  Step 3+4 (SwiGLU+GEMM2):  {t4:.1f} ms")

    t5 = time_fn(lora2_grouped, intermediate, down_ws, lora_info,
                 inputs["w2_lora_a"], inputs["w2_lora_b"])
    print(f"  Step 5 (LoRA2):           {t5:.1f} ms")

    t6 = time_fn(weighted_unpermute, down_ws, permuted_weights,
                 token_indices, output_ours)
    print(f"  Step 6 (unpermute):       {t6:.1f} ms")

    print(f"  Sum:                      {t0+t1+t2+t4+t5+t6:.1f} ms")
