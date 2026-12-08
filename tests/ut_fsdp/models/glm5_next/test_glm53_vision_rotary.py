# Copyright 2026 Huawei Technologies Co., Ltd.
"""Vision rotary forward/backward checks, including the original CPU fallback."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None


def load_rotary(npu_module, arch35=False):
    path = (Path(__file__).resolve().parents[4]
            / "mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in {"rotate_half", "apply_rotary_pos_emb_vision"}]
    namespace = dict(torch=torch, torch_npu=npu_module, IS_NPU_AVAILABLE=True,
                     is_arch35=lambda: arch35)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["apply_rotary_pos_emb_vision"]


def reference(q, k, cos, sin):
    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        return torch.cat((-right, left), dim=-1)

    result = []
    for x in (q, k):
        # Match the original shared FP32 cast, including its backward rounding.
        fp32 = x.float()
        result.append((fp32 * cos.unsqueeze(-2).float()
                       + rotate(fp32) * sin.unsqueeze(-2).float()).to(x.dtype))
    return tuple(result)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("arch35", [False, True])
def test_cpu_fallback_forward_backward_when_npu_is_installed(dtype, arch35):
    def unexpected_npu_call(*args):
        raise AssertionError("CPU tensors must not call an NPU operator")

    function = load_rotary(SimpleNamespace(npu_rotary_mul=unexpected_npu_call), arch35)
    torch.manual_seed(42)
    q = torch.randn(17, 4, 64, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    angle = torch.randn(17, 32).repeat(1, 2)
    cos, sin = angle.cos(), angle.sin()
    outputs = function(q, k, cos, sin, use_fused=True)
    expected = reference(q, k, cos, sin)
    gradients = tuple(torch.randn_like(x) for x in outputs)
    actual_grads = torch.autograd.grad(outputs, (q, k), gradients)
    expected_grads = torch.autograd.grad(expected, (q, k), gradients)
    for actual, target in zip(outputs + actual_grads, expected + expected_grads):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


@pytest.mark.skipif(torch_npu is None or not torch.npu.is_available(), reason="requires an available NPU")
@pytest.mark.parametrize("tokens", [257, 8192])
def test_npu_bf16_matches_frozen_fusion_and_fp32_reference(tokens):
    from mindspeed_mm.fsdp.utils.device import is_arch35

    if not is_arch35():
        pytest.skip("requires Ascend 950PR&950DT products")
    function = load_rotary(torch_npu, arch35=is_arch35())
    torch.manual_seed(42)
    q = torch.randn(tokens, 16, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    angle = torch.randn(tokens, 32, device="npu").repeat(1, 2)
    cos, sin = angle.cos(), angle.sin()
    outputs = function(q, k, cos, sin, use_fused=True)
    frozen = tuple(torch_npu.npu_rotary_mul(x, cos.unsqueeze(-2).contiguous(),
                                           sin.unsqueeze(-2).contiguous()) for x in (q, k))
    expected = reference(q, k, cos, sin)
    gradients = tuple(torch.randn_like(x) for x in outputs)
    actual_grads = torch.autograd.grad(outputs, (q, k), gradients)
    frozen_grads = torch.autograd.grad(frozen, (q, k), gradients)
    expected_grads = torch.autograd.grad(expected, (q, k), gradients)
    for actual, target in zip(outputs + actual_grads, frozen + frozen_grads):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    for actual, target in zip(outputs + actual_grads, expected + expected_grads):
        torch.testing.assert_close(actual, target, rtol=0.02, atol=0.02)
