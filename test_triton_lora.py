"""Test Triton LoRA kernels — block-parallel over tokens."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lora_fused_kernel(
    input_ptr, output_ptr,
    lora_a_ptr, lora_b_ptr,
    active_idx_ptr,
    token_eids_ptr, token_lids_ptr,
    N_active,
    INPUT_DIM: tl.constexpr, OUTPUT_DIM: tl.constexpr, RANK: tl.constexpr,
    stride_input_row, stride_output_row,
    stride_la_lora, stride_la_expert, stride_la_rank, stride_la_k,
    stride_lb_lora, stride_lb_expert, stride_lb_n, stride_lb_rank,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Each program handles BLOCK_M tokens. Vectorized over K (pass A) and N (pass B).

    Grid: (ceil(N_active / BLOCK_M),)
    """
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M

    m_range = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_range < N_active

    # Load token info for this block
    global_indices = tl.load(active_idx_ptr + m_range, mask=m_mask, other=0)
    eids = tl.load(token_eids_ptr + m_range, mask=m_mask, other=0)
    lids = tl.load(token_lids_ptr + m_range, mask=m_mask, other=0)

    # Per-token lora_a base offsets
    la_base = lids * stride_la_lora + eids * stride_la_expert  # (BLOCK_M,)
    lb_base = lids * stride_lb_lora + eids * stride_lb_expert

    # Pass A: compute (BLOCK_M, RANK) intermediate
    # Since we can't index 2D tensors with scalar r, we process one rank at a time
    # and store to a flat (BLOCK_M * RANK) buffer, then reshape for pass B.
    # Actually simpler: store pass A results to an intermediate tensor, then do pass B.

    # For pass A, iterate over ranks and K blocks
    # For each rank r, compute sum_k(input[m, k] * lora_a[r, k]) for all m in block
    rank_range = tl.arange(0, RANK)

    # We'll accumulate pass B directly: for each output block,
    # for each rank, load lora_a row, dot with input, multiply by lora_b column, accumulate

    # Combined pass A+B: output[m, n] += sum_r(sum_k(input[m, k] * a[r, k]) * b[n, r])
    # Reorder: for each k_block, for each r, accumulate a[r,k]*input[m,k], then multiply by b
    # This avoids storing the intermediate (BLOCK_M, RANK) tensor

    for n_start in range(0, OUTPUT_DIM, BLOCK_N):
        n_range = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_range < OUTPUT_DIM

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        for r in range(RANK):
            # Pass A for rank r: dot(input[m,:], lora_a[r,:]) -> scalar per token
            dot_r = tl.zeros([BLOCK_M], dtype=tl.float32)
            for k_start in range(0, INPUT_DIM, BLOCK_K):
                k_range = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_range < INPUT_DIM

                inp_offsets = global_indices[:, None] * stride_input_row + k_range[None, :]
                inp = tl.load(input_ptr + inp_offsets,
                             mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

                a_offsets = la_base[:, None] + r * stride_la_rank + k_range[None, :] * stride_la_k
                a_vals = tl.load(lora_a_ptr + a_offsets,
                               mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

                dot_r += tl.sum(inp * a_vals, axis=1)  # (BLOCK_M,)

            # Pass B for rank r: acc[m, n] += dot_r[m] * lora_b[n, r]
            b_offsets = lb_base[:, None] + n_range[None, :] * stride_lb_n + r * stride_lb_rank
            b_vals = tl.load(lora_b_ptr + b_offsets,
                           mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            acc += dot_r[:, None] * b_vals

        out_offsets = global_indices[:, None] * stride_output_row + n_range[None, :]
        out_vals = tl.load(output_ptr + out_offsets,
                          mask=m_mask[:, None] & n_mask[None, :]).to(tl.float32)
        tl.store(output_ptr + out_offsets, (out_vals + acc).to(tl.bfloat16),
                mask=m_mask[:, None] & n_mask[None, :])


def fused_lora_blockm(input_tensor, output_tensor, lora_a, lora_b,
                       active_idx, token_eids, token_lids, BLOCK_M=32):
    N_active = active_idx.shape[0]
    INPUT_DIM = input_tensor.shape[1]
    OUTPUT_DIM = lora_b.shape[2]
    RANK = lora_a.shape[2]

    grid = ((N_active + BLOCK_M - 1) // BLOCK_M,)

    _lora_fused_kernel[grid](
        input_tensor, output_tensor,
        lora_a, lora_b,
        active_idx, token_eids, token_lids,
        N_active,
        INPUT_DIM, OUTPUT_DIM, RANK,
        input_tensor.stride(0), output_tensor.stride(0),
        lora_a.stride(0), lora_a.stride(1), lora_a.stride(2), lora_a.stride(3),
        lora_b.stride(0), lora_b.stride(1), lora_b.stride(2), lora_b.stride(3),
        BLOCK_M, min(INPUT_DIM, 256), min(OUTPUT_DIM, 256),
    )


if __name__ == "__main__":
    device = "cuda"
    torch.manual_seed(42)

    N_active = 50000
    HIDDEN = 6144
    INTER = 2048
    RANK = 16
    MAX_LORAS = 8
    LOCAL_EXPERTS = 8

    input_t = torch.randn(60000, HIDDEN, dtype=torch.bfloat16, device=device)
    lora_a = torch.randn(MAX_LORAS, LOCAL_EXPERTS, RANK, HIDDEN, dtype=torch.bfloat16, device=device) * 0.01
    lora_b = torch.randn(MAX_LORAS, LOCAL_EXPERTS, INTER, RANK, dtype=torch.bfloat16, device=device) * 0.01

    active_idx = torch.arange(N_active, device=device, dtype=torch.int64)
    token_eids = torch.randint(0, LOCAL_EXPERTS, (N_active,), device=device, dtype=torch.int32)
    token_lids = torch.randint(0, MAX_LORAS, (N_active,), device=device, dtype=torch.int32)

    # Correctness
    output_ref = torch.zeros(60000, INTER, dtype=torch.bfloat16, device=device)
    for i in range(min(N_active, 1000)):
        e, l, gi = token_eids[i].item(), token_lids[i].item(), active_idx[i].item()
        output_ref[gi] += input_t[gi] @ lora_a[l, e].T @ lora_b[l, e].T

    output_fused = torch.zeros_like(output_ref)
    fused_lora_blockm(input_t, output_fused, lora_a, lora_b,
                      active_idx[:1000], token_eids[:1000], token_lids[:1000])
    torch.cuda.synchronize()
    diff = (output_ref - output_fused).abs()
    print(f"Correctness (first 1000): max diff = {diff.max().item():.4e}")

    # Benchmark
    output_fused.zero_()
    for _ in range(3):
        fused_lora_blockm(input_t, output_fused, lora_a, lora_b,
                          active_idx, token_eids, token_lids)
    torch.cuda.synchronize()

    N = 100
    for block_m in [4, 8, 16, 32]:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(N):
            fused_lora_blockm(input_t, output_fused, lora_a, lora_b,
                              active_idx, token_eids, token_lids, BLOCK_M=block_m)
        e.record()
        torch.cuda.synchronize()
        print(f"BLOCK_M={block_m}: {s.elapsed_time(e)/N:.3f} ms  ({(N_active+block_m-1)//block_m} programs)")

    # Compare with existing approaches
    from fused_kernels import fused_lora
    output_fused.zero_()
    for _ in range(3):
        fused_lora(input_t, output_fused, lora_a, lora_b, active_idx, token_eids, token_lids)
    torch.cuda.synchronize()
    s.record()
    for _ in range(N):
        fused_lora(input_t, output_fused, lora_a, lora_b, active_idx, token_eids, token_lids)
    e.record()
    torch.cuda.synchronize()
    print(f"Current per-token Triton: {s.elapsed_time(e)/N:.3f} ms")
