"""
Fused Triton kernels for MoE + LoRA pipeline.

Eliminates Python dispatch overhead by fusing multiple operations into single kernel launches.
"""

import torch
import triton
import triton.language as tl


# ─── Fused Weighted Unpermute ─────────────────────────────────────────────────

@triton.jit
def _fused_weighted_unpermute_kernel(
    down_ptr, weights_ptr, indices_ptr, output_ptr,
    N_total, HIDDEN: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    """Each program handles one token. Vectorized read/write over HIDDEN dim."""
    token_id = tl.program_id(0)

    # Load weight and output row index
    w = tl.load(weights_ptr + token_id)
    out_row = tl.load(indices_ptr + token_id)

    # Process HIDDEN dim in blocks
    for col_start in range(0, HIDDEN, BLOCK_SIZE):
        cols = col_start + tl.arange(0, BLOCK_SIZE)
        mask = cols < HIDDEN

        # Read down[token_id, cols]
        down_vals = tl.load(down_ptr + token_id * HIDDEN + cols, mask=mask)

        # Weighted value
        weighted = (down_vals.to(tl.float32) * w).to(tl.bfloat16)

        # Atomic add to output[out_row, cols]
        tl.atomic_add(output_ptr + out_row * HIDDEN + cols, weighted, mask=mask)


def fused_weighted_unpermute(down, weights, indices, output):
    """Fused: output[indices[i]] += weights[i] * down[i, :] via Triton."""
    N_total = down.shape[0]
    HIDDEN = down.shape[1]
    BLOCK_SIZE = min(HIDDEN, 1024)

    _fused_weighted_unpermute_kernel[(N_total,)](
        down, weights, indices, output,
        N_total, HIDDEN, BLOCK_SIZE,
    )


# ─── Fused LoRA2 (simpler: no gate/up split) ─────────────────────────────────
#
# For each active token i:
#   expert, lora = lookup(i)
#   tmp[r] = sum_k(input[i, k] * lora_a[lora, expert, r, k])   (r=0..RANK-1)
#   output[i, n] += sum_r(tmp[r] * lora_b[lora, expert, n, r]) (n=0..OUTPUT_DIM-1)
#
# The key: RANK=16 is tiny. Each thread can compute the full rank-16 reduction.

@triton.jit
def _fused_lora_kernel(
    # Data pointers
    input_ptr, output_ptr,
    # LoRA weight pointers
    lora_a_ptr, lora_b_ptr,
    # Group info
    active_idx_ptr,   # (N_active,) — global token indices
    token_eids_ptr,   # (N_active,) — expert id per active token
    token_lids_ptr,   # (N_active,) — lora id per active token
    # Dimensions
    N_active,
    INPUT_DIM: tl.constexpr,
    OUTPUT_DIM: tl.constexpr,
    RANK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    # Input/output row strides (to handle non-contiguous slices)
    stride_input_row,
    stride_output_row,
    # Strides for lora_a: (MAX_LORAS, NUM_EXPERTS, RANK, INPUT_DIM)
    stride_la_lora, stride_la_expert, stride_la_rank, stride_la_k,
    # Strides for lora_b: (MAX_LORAS, NUM_EXPERTS, OUTPUT_DIM, RANK)
    stride_lb_lora, stride_lb_expert, stride_lb_n, stride_lb_rank,
    # Block sizes
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Each program handles one active token.

    Strategy: since RANK is small (16), unroll the rank dimension.
    Use tl.arange for vectorized loads over K and N dims.
    """
    pid = tl.program_id(0)
    if pid >= N_active:
        return

    # Load token info
    global_idx = tl.load(active_idx_ptr + pid)
    eid = tl.load(token_eids_ptr + pid)
    lid = tl.load(token_lids_ptr + pid)

    lora_a_base = lora_a_ptr + lid * stride_la_lora + eid * stride_la_expert
    lora_b_base = lora_b_ptr + lid * stride_lb_lora + eid * stride_lb_expert

    # Pass A: compute tmp[r] for all ranks
    # Process K dimension in blocks, accumulate into rank-sized accumulators
    # We use a (RANK, BLOCK_K) tile approach but since RANK is constexpr,
    # we unroll over ranks

    # Load all ranks' contributions in blocks of K
    rank_range = tl.arange(0, RANK)  # (RANK,)

    # Accumulate pass A results: shape (RANK,)
    tmp = tl.zeros([RANK], dtype=tl.float32)

    for k_start in range(0, INPUT_DIM, BLOCK_K):
        k_range = k_start + tl.arange(0, BLOCK_K)  # (BLOCK_K,)
        k_mask = k_range < INPUT_DIM

        # Load input row: (BLOCK_K,) — use stride for non-contiguous support
        inp_vals = tl.load(input_ptr + global_idx * stride_input_row + k_range,
                          mask=k_mask, other=0.0).to(tl.float32)

        # Load lora_a block: (RANK, BLOCK_K)
        # lora_a[lid, eid, r, k] at offset: r * stride_la_rank + k * stride_la_k
        a_offsets = (rank_range[:, None] * stride_la_rank +
                     k_range[None, :] * stride_la_k)  # (RANK, BLOCK_K)
        a_mask = k_mask[None, :]  # broadcast
        a_vals = tl.load(lora_a_base + a_offsets, mask=a_mask, other=0.0).to(tl.float32)

        # Dot product: (RANK, BLOCK_K) * (1, BLOCK_K) -> sum over K -> (RANK,)
        tmp += tl.sum(a_vals * inp_vals[None, :], axis=1)

    # Pass B: output[n] += sum_r(tmp[r] * lora_b[n, r])
    for n_start in range(0, OUTPUT_DIM, BLOCK_N):
        n_range = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_range < OUTPUT_DIM

        # Load lora_b block: (BLOCK_N, RANK)
        b_offsets = (n_range[:, None] * stride_lb_n +
                     rank_range[None, :] * stride_lb_rank)  # (BLOCK_N, RANK)
        b_mask = n_mask[:, None]
        b_vals = tl.load(lora_b_base + b_offsets, mask=b_mask, other=0.0).to(tl.float32)

        # Matmul: (BLOCK_N, RANK) @ (RANK,) -> (BLOCK_N,)
        acc = tl.sum(b_vals * tmp[None, :], axis=1)

        # Read-modify-write to output (use stride for non-contiguous slices)
        out_offset = global_idx * stride_output_row + n_range
        out_vals = tl.load(output_ptr + out_offset, mask=n_mask).to(tl.float32)
        tl.store(output_ptr + out_offset,
                (out_vals + acc).to(tl.bfloat16), mask=n_mask)


def fused_lora(
    input_tensor,     # (total_tokens, INPUT_DIM) bf16
    output_tensor,    # (total_tokens, OUTPUT_DIM) bf16 — accumulated in-place (may be non-contiguous)
    lora_a,           # (MAX_LORAS, LOCAL_EXPERTS, RANK, INPUT_DIM) bf16
    lora_b,           # (MAX_LORAS, LOCAL_EXPERTS, OUTPUT_DIM, RANK) bf16
    active_idx,       # (N_active,) int64 — which tokens are active
    token_eids,       # (N_active,) int32 — expert id per active token
    token_lids,       # (N_active,) int32 — lora id per active token
):
    """Fused LoRA: input @ lora_a.T @ lora_b.T accumulated into output at scattered positions."""
    N_active = active_idx.shape[0]
    INPUT_DIM = input_tensor.shape[1]
    OUTPUT_DIM = lora_b.shape[2]  # Use lora_b's dim, not output slice dim
    RANK = lora_a.shape[2]
    NUM_EXPERTS = lora_a.shape[1]

    BLOCK_K = min(INPUT_DIM, 512)
    BLOCK_N = min(OUTPUT_DIM, 512)

    _fused_lora_kernel[(N_active,)](
        input_tensor, output_tensor,
        lora_a, lora_b,
        active_idx, token_eids, token_lids,
        N_active,
        INPUT_DIM, OUTPUT_DIM, RANK, NUM_EXPERTS,
        # input/output strides (row stride)
        input_tensor.stride(0),
        output_tensor.stride(0),
        # lora_a strides
        lora_a.stride(0), lora_a.stride(1), lora_a.stride(2), lora_a.stride(3),
        # lora_b strides
        lora_b.stride(0), lora_b.stride(1), lora_b.stride(2), lora_b.stride(3),
        BLOCK_K, BLOCK_N,
    )


# ─── Test ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = "cuda"
    torch.manual_seed(42)

    # Test fused weighted unpermute
    print("=== Fused Weighted Unpermute ===")
    N_total = 58000
    HIDDEN = 6144
    NUM_TOKENS = 262144

    down = torch.randn(N_total, HIDDEN, dtype=torch.bfloat16, device=device)
    weights = torch.randn(N_total, dtype=torch.float32, device=device)
    indices = torch.randint(0, NUM_TOKENS, (N_total,), device=device, dtype=torch.int64)

    # Reference
    output_ref = torch.zeros(NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device=device)
    weighted = (weights.unsqueeze(1) * down).to(torch.bfloat16)
    output_ref.scatter_add_(0, indices.unsqueeze(1).expand_as(weighted), weighted)

    # Fused
    output_fused = torch.zeros(NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device=device)
    fused_weighted_unpermute(down, weights, indices, output_fused)
    torch.cuda.synchronize()

    diff = (output_ref - output_fused).abs()
    print(f"  Max abs diff: {diff.max().item():.4e}")
    print(f"  PASS" if diff.max().item() < 0.1 else "  FAIL")

    # Timing
    for _ in range(3):
        fused_weighted_unpermute(down, weights, indices, output_fused)
    torch.cuda.synchronize()

    N = 100
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(N):
        fused_weighted_unpermute(down, weights, indices, output_fused)
    end.record()
    torch.cuda.synchronize()
    print(f"  Fused Triton: {start.elapsed_time(end)/N:.3f} ms")

    start.record()
    for _ in range(N):
        output_ref.zero_()
        weighted = (weights.unsqueeze(1) * down).to(torch.bfloat16)
        output_ref.scatter_add_(0, indices.unsqueeze(1).expand_as(weighted), weighted)
    end.record()
    torch.cuda.synchronize()
    print(f"  PyTorch ops:  {start.elapsed_time(end)/N:.3f} ms")

    # Test fused LoRA
    print("\n=== Fused LoRA ===")
    N_active = 50000
    INPUT_DIM = 2048
    OUTPUT_DIM = 6144
    RANK = 16
    MAX_LORAS = 8
    LOCAL_EXPERTS = 8

    input_t = torch.randn(60000, INPUT_DIM, dtype=torch.bfloat16, device=device)
    output_t = torch.zeros(60000, OUTPUT_DIM, dtype=torch.bfloat16, device=device)
    lora_a = torch.randn(MAX_LORAS, LOCAL_EXPERTS, RANK, INPUT_DIM,
                          dtype=torch.bfloat16, device=device) * 0.01
    lora_b = torch.randn(MAX_LORAS, LOCAL_EXPERTS, OUTPUT_DIM, RANK,
                          dtype=torch.bfloat16, device=device) * 0.01

    active_idx = torch.arange(N_active, device=device, dtype=torch.int64)
    token_eids = torch.randint(0, LOCAL_EXPERTS, (N_active,), device=device, dtype=torch.int32)
    token_lids = torch.randint(0, MAX_LORAS, (N_active,), device=device, dtype=torch.int32)

    # Reference: per-token bmm
    output_ref2 = torch.zeros_like(output_t)
    for i in range(min(N_active, 1000)):  # Only check first 1000 for speed
        e = token_eids[i].item()
        l = token_lids[i].item()
        gi = active_idx[i].item()
        h = input_t[gi]
        delta = h @ lora_a[l, e].T @ lora_b[l, e].T
        output_ref2[gi] += delta

    # Fused
    output_fused2 = torch.zeros_like(output_t)
    fused_lora(input_t, output_fused2, lora_a, lora_b,
               active_idx[:1000], token_eids[:1000], token_lids[:1000])
    torch.cuda.synchronize()

    diff2 = (output_ref2 - output_fused2).abs()
    print(f"  Max abs diff (first 1000): {diff2.max().item():.4e}")
    print(f"  PASS" if diff2.max().item() < 0.5 else "  FAIL")

    # Timing at full scale
    output_fused2.zero_()
    for _ in range(3):
        fused_lora(input_t, output_fused2, lora_a, lora_b,
                   active_idx, token_eids, token_lids)
    torch.cuda.synchronize()

    start.record()
    for _ in range(N):
        fused_lora(input_t, output_fused2, lora_a, lora_b,
                   active_idx, token_eids, token_lids)
    end.record()
    torch.cuda.synchronize()
    print(f"  Fused Triton LoRA2: {start.elapsed_time(end)/N:.3f} ms")
