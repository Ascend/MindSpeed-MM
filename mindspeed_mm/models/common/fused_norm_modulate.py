"""S2-d DiT fusion: triton fused fp32-LayerNorm + modulate kernel.

Eager baseline (wan_dit.py WanDiTBlock):
    self_attn_input = modulate(norm1(latents.to(fp32)), shift_msa, scale_msa)  # cast回bf16
    where modulate(x, shift, scale) = x * (1 + scale) + shift
    norm1 = nn.LayerNorm(hidden, eps, elementwise_affine=False)  (fp32 compute via .to(fp32))

Fused triton kernel: LayerNorm(fp32) + x*(1+scale)+shift in ONE kernel,
avoiding intermediate global-memory round-trips (norm out -> read -> modulate).

A/B contract (single variable):
    arm A (eager):  current WanDiTBlock path (norm1 fp32 + modulate)
    arm B (fused):  triton fused_norm_modulate replaces the norm1+modulate chain
Both arms: identical weights/data/parallel config; only the norm+modulate chain differs.
"""
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def fused_norm_modulate_kernel(
    X_ptr, SHIFT_ptr, SCALE_ptr, OUT_ptr,
    N,          # hidden dim (per row)
    eps,
    stride_xm, stride_xn,
    stride_sm, stride_sn,   # shift/scale: [B*S, N] or broadcast [1, N]
    stride_om, stride_on,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_xm + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
    # LayerNorm (no affine): mean/var over N
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = xc * rstd

    sh = tl.load(SHIFT_ptr + row * stride_sm + cols * stride_sn, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(SCALE_ptr + row * stride_sm + cols * stride_sn, mask=mask, other=0.0).to(tl.float32)
    out = xn * (1.0 + sc) + sh
    tl.store(OUT_ptr + row * stride_om + cols * stride_on, out, mask=mask)


def fused_norm_modulate(x, shift, scale, eps=1e-6):
    """x: [M, N] bf16; shift/scale: [M, N] or [1, N] fp32/bf16; returns [M, N] bf16."""
    M, N = x.shape
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BLOCK_N = triton.next_power_of_2(N)
    # broadcast shift/scale to [M, N] if needed
    if shift.shape[0] == 1:
        shift = shift.expand(M, N)
    if scale.shape[0] == 1:
        scale = scale.expand(M, N)
    grid = (M,)
    fused_norm_modulate_kernel[grid](
        x, shift, scale, out, N, eps,
        x.stride(0), x.stride(1),
        shift.stride(0), shift.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_N=BLOCK_N,
    )
    return out


def eager_norm_modulate(x, shift, scale, eps=1e-6):
    """Eager reference: fp32 LayerNorm (no affine) + modulate, cast back to x.dtype."""
    dtype = x.dtype
    xf = x.float()
    vn = torch.nn.functional.layer_norm(xf, (xf.shape[-1],), eps=eps)
    out = vn * (1.0 + scale.float()) + shift.float()
    return out.to(dtype)


def main():
    torch.npu.set_device(0)
    torch.manual_seed(1234)
    print("TRITON", triton.__version__)

    for (M, N) in [(64, 3072), (256, 3072), (1024, 3072)]:
        x = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
        shift = torch.randn(1, N, dtype=torch.float32, device="npu") * 0.1
        scale = torch.randn(1, N, dtype=torch.float32, device="npu") * 0.1

        ref = eager_norm_modulate(x, shift, scale)
        out = fused_norm_modulate(x, shift, scale)
        diff = (out.float() - ref.float()).abs()
        max_diff = diff.max().item()
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        print(f"SHAPE M={M} N={N} max_diff={max_diff:.6e} cos={cos:.8f}")
        assert max_diff < 2e-2, f"fused kernel mismatch at M={M}"
    print("FUSED_NORM_MODULATE_PASS")


if __name__ == "__main__":
    main()