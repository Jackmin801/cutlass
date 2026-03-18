"""
Fused MoE + LoRA pipeline for Blackwell (SM100)

Pipeline:
  Step 0: Permute — sort tokens by expert, build grouped GEMM metadata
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

USE_CUTLASS = True  # Toggle between CUTLASS and reference GEMM


# ─── CUTLASS GEMM setup (lazy import) ─────────────────────────────────────────

_cutlass_gemm1 = None
_cutlass_gemm2 = None
_w1_sf_converted = None  # Pre-converted weight SFs per expert
_w2_sf_converted = None


def _init_cutlass_gemms():
    """Initialize CUTLASS grouped blockscaled GEMM wrappers (once)."""
    global _cutlass_gemm1, _cutlass_gemm2
    if _cutlass_gemm1 is not None:
        return
    from cutlass_gemm_wrapper import CutlassGroupedBlockscaledGemm
    _cutlass_gemm1 = CutlassGroupedBlockscaledGemm(
        sf_vec_size=32, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1))
    _cutlass_gemm2 = CutlassGroupedBlockscaledGemm(
        sf_vec_size=32, mma_tiler_mn=(128, 128), cluster_shape_mn=(1, 1))


def preprocess_weights(w1, q1, w2, q2):
    """Pre-convert weight block scales to MXFP8 per-32-vector format.

    Called once at init. Converts FP32 per-128x128 block scales to
    per-32-along-K float32 scales (ready for fast GPU MMA layout conversion).

    w1: (LOCAL_EXPERTS, 2, INTER, HIDDEN) fp8
    q1: (LOCAL_EXPERTS, 2, INTER//128, HIDDEN//128) f32
    w2: (LOCAL_EXPERTS, HIDDEN, INTER) fp8
    q2: (LOCAL_EXPERTS, HIDDEN//128, INTER//128) f32
    """
    global _w1_sf_converted, _w2_sf_converted
    from cutlass_gemm_wrapper import fp32_blockscales_to_mxfp8_sf

    num_experts = w1.shape[0]
    INTER = w1.shape[2]
    HIDDEN = w1.shape[3]
    sf_vec = 32

    # w1: (E, 2, INTER, HIDDEN) → view per-expert as (2*INTER, HIDDEN)
    # q1: (E, 2, INTER//128, HIDDEN//128) → view as (2*INTER//128, HIDDEN//128)
    _w1_sf_converted = []
    for e in range(num_experts):
        q1_e = q1[e].reshape(-1, q1.shape[-1])  # (2*INTER//128, HIDDEN//128)
        sf = fp32_blockscales_to_mxfp8_sf(q1_e, 2 * INTER, HIDDEN, sf_vec)  # (2*INTER, HIDDEN//32)
        _w1_sf_converted.append(sf)

    # w2: (E, HIDDEN, INTER)
    # q2: (E, HIDDEN//128, INTER//128)
    _w2_sf_converted = []
    for e in range(num_experts):
        sf = fp32_blockscales_to_mxfp8_sf(q2[e], HIDDEN, INTER, sf_vec)  # (HIDDEN, INTER//32)
        _w2_sf_converted.append(sf)


# ─── Step 0: Permutation ──────────────────────────────────────────────────────

def moe_permute(hidden_states, topk_ids, topk_weights, lora_ids, num_experts):
    N, K = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    flat_token_idx = torch.arange(N, device=topk_ids.device).unsqueeze(1).expand(N, K).reshape(-1)

    valid = flat_ids >= 0
    v_ids = flat_ids[valid]
    v_weights = flat_weights[valid]
    v_tok = flat_token_idx[valid]
    v_lora = lora_ids[v_tok]

    order = v_ids.argsort(stable=True)
    sorted_ids = v_ids[order]

    expert_offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device=topk_ids.device)
    expert_offsets.scatter_add_(0, sorted_ids.to(torch.int64) + 1,
                                torch.ones_like(sorted_ids, dtype=torch.int64))
    expert_offsets = expert_offsets.cumsum(0)

    return (
        hidden_states[v_tok[order]],
        v_weights[order],
        v_lora[order],
        v_tok[order],
        expert_offsets,
    )


# ─── Step 1: GEMM1 ────────────────────────────────────────────────────────────

def gemm1_blockscaled_ref(permuted_h, w1, q1, expert_offsets, gate_up):
    """Reference: per-expert dequantized matmul."""
    for e in range(w1.shape[0]):
        s, t = expert_offsets[e].item(), expert_offsets[e + 1].item()
        if s == t:
            continue
        w1_e = _dequantize_fp8_block(w1[e], q1[e])
        w1_flat = w1_e.reshape(-1, w1_e.shape[-1])
        gate_up[s:t] = (permuted_h[s:t].float() @ w1_flat.T).to(torch.bfloat16)
    return gate_up


def gemm1_blockscaled_cutlass(permuted_h, w1, expert_offsets, gate_up):
    """CUTLASS: grouped blockscaled GEMM for gate+up."""
    from cutlass_gemm_wrapper import quantize_activation_mxfp8

    num_experts = w1.shape[0]
    INTER = w1.shape[2]
    HIDDEN = w1.shape[3]
    sf_vec = 32

    a_list, b_list, sfa_list, sfb_list, c_list = [], [], [], [], []
    problem_sizes = []
    offsets_cpu = expert_offsets.cpu()

    for e in range(num_experts):
        s, t = offsets_cpu[e].item(), offsets_cpu[e + 1].item()
        if s == t:
            continue
        M_e = t - s

        # Quantize activation slice to FP8 + scales
        h_fp8, h_sf = quantize_activation_mxfp8(permuted_h[s:t], sf_vec)

        # Weight: view (2, INTER, HIDDEN) as (2*INTER, HIDDEN), already FP8
        w1_e_fp8 = w1[e].reshape(-1, HIDDEN).contiguous()

        a_list.append(h_fp8)
        b_list.append(w1_e_fp8)
        sfa_list.append(h_sf)
        sfb_list.append(_w1_sf_converted[e])
        c_list.append(gate_up[s:t])
        problem_sizes.append((M_e, 2 * INTER, HIDDEN, 1))

    if problem_sizes:
        _cutlass_gemm1(a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes)

    return gate_up


# ─── Step 2: LoRA1 ────────────────────────────────────────────────────────────

def _build_expert_assign(num_tokens, expert_offsets):
    """Build a tensor mapping each permuted position to its expert id."""
    expert_assign = torch.empty(num_tokens, dtype=torch.int32, device=expert_offsets.device)
    offsets_cpu = expert_offsets.cpu()
    for e in range(expert_offsets.shape[0] - 1):
        s, t = offsets_cpu[e].item(), offsets_cpu[e + 1].item()
        if s < t:
            expert_assign[s:t] = e
    return expert_assign


def _build_grouped_mm_args(active_idx, pair_key, input_tensor, max_loras, device):
    """Vectorized group building for _grouped_mm. No Python loops.

    Returns: (padded_input, slots, pos_in_group, unique_keys, num_groups, max_m)
    """
    active_keys = pair_key[active_idx]
    unique_keys, inverse = active_keys.unique(return_inverse=True)
    num_groups = unique_keys.shape[0]

    # Count per group and find max
    group_counts = torch.zeros(num_groups, dtype=torch.int64, device=device)
    group_counts.scatter_add_(0, inverse, torch.ones_like(inverse))
    max_m = group_counts.max().item()

    # Compute position within each group (vectorized)
    # Sort by group, then use cumsum within each group
    sort_order = inverse.argsort(stable=True)
    sorted_inverse = inverse[sort_order]

    # Position = cumulative count within each group - 1
    ones = torch.ones_like(sorted_inverse)
    cumsum = torch.zeros_like(sorted_inverse)
    cumsum[0] = 0
    same_group = sorted_inverse[1:] == sorted_inverse[:-1]
    running = torch.zeros_like(sorted_inverse)
    running[0] = 0
    # Use cumsum trick: reset at group boundaries
    group_start = torch.zeros_like(sorted_inverse)
    group_start[0] = 1
    group_start[1:] = (~same_group).long()
    # Cumulative position within group
    pos_sorted = torch.zeros_like(sorted_inverse)
    for_cumsum = ones.clone()
    for_cumsum[0] = 0
    for_cumsum[1:] = same_group.long()
    # Actually, simplest vectorized approach: argsort within groups
    # pos = rank within group = cumcount
    offsets = torch.zeros(num_groups, dtype=torch.int64, device=device)
    offsets[1:] = group_counts[:-1].cumsum(0)
    global_rank = torch.arange(sorted_inverse.shape[0], device=device)
    pos_sorted = global_rank - offsets[sorted_inverse[sort_order.argsort()]]

    # Unsort
    pos_in_group = torch.empty_like(inverse)
    pos_in_group[sort_order] = global_rank - offsets[sorted_inverse]

    DIM = input_tensor.shape[-1]
    padded = torch.zeros(num_groups, max_m, DIM, dtype=input_tensor.dtype, device=device)
    padded[inverse, pos_in_group] = input_tensor[active_idx]

    return padded, inverse, pos_in_group, unique_keys, num_groups, max_m


def lora1_grouped(permuted_h, gate_up, permuted_lora_ids, expert_offsets,
                  w1_lora_a, w1_lora_b):
    """LoRA1 via _grouped_mm: all (expert, lora_id) groups in one kernel."""
    INTER = w1_lora_b.shape[3]
    active = permuted_lora_ids >= 0
    if not active.any():
        return

    expert_assign = _build_expert_assign(permuted_h.shape[0], expert_offsets)
    pair_key = torch.full_like(expert_assign, -1, dtype=torch.int64)
    pair_key[active] = (expert_assign[active].long() * MAX_LORAS + permuted_lora_ids[active].long())

    active_idx = torch.where(active)[0]
    h_padded, slots, pos, unique_keys, G, max_m = _build_grouped_mm_args(
        active_idx, pair_key, permuted_h, MAX_LORAS, permuted_h.device)

    # Stack weights via advanced indexing (no Python loop)
    expert_ids = (unique_keys // MAX_LORAS).long()
    lora_ids = (unique_keys % MAX_LORAS).long()

    # w1_lora_a: (MAX_LORAS, LOCAL_EXPERTS, 2, RANK, HIDDEN)
    # Need: (G, HIDDEN, RANK) = w1_lora_a[lids, eids, 0/1].T
    wa_gate = w1_lora_a[lora_ids, expert_ids, 0].transpose(-1, -2)  # (G, HIDDEN, RANK)
    wb_gate = w1_lora_b[lora_ids, expert_ids, 0].transpose(-1, -2)  # (G, RANK, INTER)
    wa_up = w1_lora_a[lora_ids, expert_ids, 1].transpose(-1, -2)
    wb_up = w1_lora_b[lora_ids, expert_ids, 1].transpose(-1, -2)

    # 4 grouped matmuls (2 passes × gate/up)
    tmp_gate = torch._grouped_mm(h_padded, wa_gate)
    delta_gate = torch._grouped_mm(tmp_gate, wb_gate)
    tmp_up = torch._grouped_mm(h_padded, wa_up)
    delta_up = torch._grouped_mm(tmp_up, wb_up)

    gate_up[active_idx, :INTER] += delta_gate[slots, pos]
    gate_up[active_idx, INTER:] += delta_up[slots, pos]


# ─── Step 3: SwiGLU ───────────────────────────────────────────────────────────

def swiglu(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


# ─── Step 4: GEMM2 ────────────────────────────────────────────────────────────

def gemm2_blockscaled_ref(intermediate, w2, q2, expert_offsets, down):
    """Reference: per-expert dequantized matmul."""
    for e in range(w2.shape[0]):
        s, t = expert_offsets[e].item(), expert_offsets[e + 1].item()
        if s == t:
            continue
        w2_e = _dequantize_fp8_block(w2[e], q2[e])
        down[s:t] = (intermediate[s:t].float() @ w2_e.T).to(torch.bfloat16)
    return down


def gemm2_blockscaled_cutlass(intermediate, w2, expert_offsets, down):
    """CUTLASS: grouped blockscaled GEMM for down projection."""
    from cutlass_gemm_wrapper import quantize_activation_mxfp8

    num_experts = w2.shape[0]
    HIDDEN = w2.shape[1]
    INTER = w2.shape[2]
    sf_vec = 32

    a_list, b_list, sfa_list, sfb_list, c_list = [], [], [], [], []
    problem_sizes = []
    offsets_cpu = expert_offsets.cpu()

    for e in range(num_experts):
        s, t = offsets_cpu[e].item(), offsets_cpu[e + 1].item()
        if s == t:
            continue
        M_e = t - s

        inter_fp8, inter_sf = quantize_activation_mxfp8(intermediate[s:t], sf_vec)
        w2_e_fp8 = w2[e].contiguous()  # (HIDDEN, INTER), already FP8

        a_list.append(inter_fp8)
        b_list.append(w2_e_fp8)
        sfa_list.append(inter_sf)
        sfb_list.append(_w2_sf_converted[e])
        c_list.append(down[s:t])
        problem_sizes.append((M_e, HIDDEN, INTER, 1))

    if problem_sizes:
        _cutlass_gemm2(a_list, b_list, sfa_list, sfb_list, c_list, problem_sizes)

    return down


# ─── Step 5: LoRA2 ────────────────────────────────────────────────────────────

def lora2_grouped(intermediate, down, permuted_lora_ids, expert_offsets,
                  w2_lora_a, w2_lora_b):
    """LoRA2 via _grouped_mm: all (expert, lora_id) groups in one kernel."""
    active = permuted_lora_ids >= 0
    if not active.any():
        return

    expert_assign = _build_expert_assign(intermediate.shape[0], expert_offsets)
    pair_key = torch.full_like(expert_assign, -1, dtype=torch.int64)
    pair_key[active] = (expert_assign[active].long() * MAX_LORAS + permuted_lora_ids[active].long())

    active_idx = torch.where(active)[0]
    inter_padded, slots, pos, unique_keys, G, max_m = _build_grouped_mm_args(
        active_idx, pair_key, intermediate, MAX_LORAS, intermediate.device)

    expert_ids = (unique_keys // MAX_LORAS).long()
    lora_ids = (unique_keys % MAX_LORAS).long()

    wa = w2_lora_a[lora_ids, expert_ids].transpose(-1, -2)  # (G, INTER, RANK)
    wb = w2_lora_b[lora_ids, expert_ids].transpose(-1, -2)  # (G, RANK, HIDDEN)

    tmp = torch._grouped_mm(inter_padded, wa)
    delta = torch._grouped_mm(tmp, wb)

    down[active_idx] += delta[slots, pos]


# ─── Step 6: Weighted unpermute ───────────────────────────────────────────────

def weighted_unpermute(down, permuted_weights, token_indices, output):
    weighted = (permuted_weights.unsqueeze(1) * down).to(output.dtype)
    output.index_add_(0, token_indices, weighted)


# ─── Utility ──────────────────────────────────────────────────────────────────

def _dequantize_fp8_block(w_fp8, scales, block_size=128):
    shape = w_fp8.shape
    *batch, M, K = shape
    w = w_fp8.to(torch.bfloat16).reshape(*batch, M // block_size, block_size,
                                          K // block_size, block_size)
    s = scales.reshape(*batch, M // block_size, 1, K // block_size, 1)
    return (w * s).reshape(shape)


# ─── Full pipeline ────────────────────────────────────────────────────────────

def fused_moe_lora_forward(
    hidden_states, topk_ids, topk_weights,
    w1, w2, q1, q2, output,
    lora_ids, w1_lora_a, w1_lora_b, w2_lora_a, w2_lora_b,
    workspace_gate_up, workspace_down,
    use_cutlass=USE_CUTLASS,
):
    output.zero_()

    # Step 0: Permute
    permuted_h, permuted_weights, permuted_lora_ids, token_indices, expert_offsets = (
        moe_permute(hidden_states, topk_ids, topk_weights, lora_ids, LOCAL_EXPERTS)
    )
    total = permuted_h.shape[0]

    # Step 1: GEMM1
    gate_up = workspace_gate_up[:total]
    if use_cutlass:
        gemm1_blockscaled_cutlass(permuted_h, w1, expert_offsets, gate_up)
    else:
        gemm1_blockscaled_ref(permuted_h, w1, q1, expert_offsets, gate_up)

    # Step 2: LoRA1
    lora1_grouped(permuted_h, gate_up, permuted_lora_ids, expert_offsets,
                  w1_lora_a, w1_lora_b)

    # Step 3: SwiGLU
    intermediate = swiglu(gate_up)

    # Step 4: GEMM2
    down = workspace_down[:total]
    if use_cutlass:
        gemm2_blockscaled_cutlass(intermediate, w2, expert_offsets, down)
    else:
        gemm2_blockscaled_ref(intermediate, w2, q2, expert_offsets, down)

    # Step 5: LoRA2
    lora2_grouped(intermediate, down, permuted_lora_ids, expert_offsets,
                  w2_lora_a, w2_lora_b)

    # Step 6: Unpermute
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

    # ── Init CUTLASS ──
    if USE_CUTLASS:
        print("Initializing CUTLASS kernels...")
        _init_cutlass_gemms()
        preprocess_weights(inputs["w1"], inputs["q1"], inputs["w2"], inputs["q2"])
        print("Done.")

    # ── Correctness: CUTLASS pipeline vs meow.py ──
    print(f"\n=== Correctness: CUTLASS vs meow.py (N={NUM_TOKENS}) ===")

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
    rel = diff / (output_meow[routed].abs() + 1e-8)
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
    permuted_h, permuted_weights, permuted_lora_ids, token_indices, expert_offsets = (
        moe_permute(inputs["hidden_states"], inputs["topk_ids"],
                     inputs["topk_weights"], inputs["lora_ids"], LOCAL_EXPERTS)
    )
    total = permuted_h.shape[0]
    gate_up = inputs["workspace_gate_up"][:total]
    down_ws = inputs["workspace_down"][:total]

    gemm1_fn = gemm1_blockscaled_cutlass if USE_CUTLASS else gemm1_blockscaled_ref
    gemm2_fn = gemm2_blockscaled_cutlass if USE_CUTLASS else gemm2_blockscaled_ref
    gemm1_args = (permuted_h, inputs["w1"], expert_offsets, gate_up) if USE_CUTLASS else \
                 (permuted_h, inputs["w1"], inputs["q1"], expert_offsets, gate_up)
    gemm2_args_fn = lambda inter: (inter, inputs["w2"], expert_offsets, down_ws) if USE_CUTLASS else \
                                  (inter, inputs["w2"], inputs["q2"], expert_offsets, down_ws)

    t0 = time_fn(moe_permute, inputs["hidden_states"], inputs["topk_ids"],
                 inputs["topk_weights"], inputs["lora_ids"], LOCAL_EXPERTS)
    print(f"  Step 0 (permute):    {t0:.1f} ms")

    t1 = time_fn(gemm1_fn, *gemm1_args)
    print(f"  Step 1 (GEMM1):      {t1:.1f} ms")

    t2 = time_fn(lora1_grouped, permuted_h, gate_up, permuted_lora_ids,
                 expert_offsets, inputs["w1_lora_a"], inputs["w1_lora_b"])
    print(f"  Step 2 (LoRA1):      {t2:.1f} ms")

    intermediate = swiglu(gate_up)
    t3 = time_fn(swiglu, gate_up)
    print(f"  Step 3 (SwiGLU):     {t3:.1f} ms")

    t4 = time_fn(gemm2_fn, *gemm2_args_fn(intermediate))
    print(f"  Step 4 (GEMM2):      {t4:.1f} ms")

    t5 = time_fn(lora2_grouped, intermediate, down_ws, permuted_lora_ids,
                 expert_offsets, inputs["w2_lora_a"], inputs["w2_lora_b"])
    print(f"  Step 5 (LoRA2):      {t5:.1f} ms")

    t6 = time_fn(weighted_unpermute, down_ws, permuted_weights,
                 token_indices, output_ours)
    print(f"  Step 6 (unpermute):  {t6:.1f} ms")

    print(f"  Sum:                 {t0+t1+t2+t3+t4+t5+t6:.1f} ms")
