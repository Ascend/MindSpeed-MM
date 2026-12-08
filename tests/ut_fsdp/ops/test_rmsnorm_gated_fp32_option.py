# Copyright 2026 Huawei Technologies Co., Ltd.
"""Check cast-policy routing and, on supported devices, FP32 reference accuracy."""
import ast
import builtins
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None


class KernelRecorder:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, kwargs))
            for tensor in args[:self.outputs]:
                tensor.zero_()
        return launch


def load_operator(a5=False, arch35=None):
    if arch35 is None:
        arch35 = a5
    path = (Path(__file__).resolve().parents[3]
            / 'mindspeed_mm/fsdp/ops/rmsnorm_gated'
            / ('rmsnorm_gated_a5.py' if a5 else 'rmsnorm_gated_triton.py'))
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = {'_program_count', '_tile_rows', '_launch_forward', '_rmsnorm_gated_forward',
             'RMSNormGatedFunction', 'rmsnorm_gated'}
    selected = [node for node in tree.body if getattr(node, 'name', None) in names]
    forward, backward, reduce = KernelRecorder(2), KernelRecorder(3), KernelRecorder(2)
    namespace = dict(
        torch=torch, Optional=Optional, is_arch35=lambda: arch35, get_vector_num=lambda device: 40,
        _supported_inputs=lambda *args: True,
        triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b,
                               next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        _MAX_FORWARD_TILE_ELEMENTS=8192, _MAX_BACKWARD_TILE_ELEMENTS=4096,
        _PREFETCH_ROW_THRESHOLD=131072,
        _rmsnorm_gated_forward_kernel=forward,
        _rmsnorm_gated_backward_kernel=backward,
        _rmsnorm_gated_reduce_dweight_kernel=reduce,
    )
    if a5:
        shared = ast.parse(path.with_name('rmsnorm_gated_triton.py').read_text(encoding='utf-8'))
        selected = [node for node in shared.body if getattr(node, 'name', None)
                    in {'_program_count', '_tile_rows'}] + selected
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['rmsnorm_gated'], forward, backward


@pytest.mark.skipif(torch_npu is None or not torch.npu.is_available(), reason="requires an available NPU")
@pytest.mark.parametrize("rows", [257, 8192])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_npu_fp32_intermediates_matches_eager_forward_backward(rows, weight_dtype, activation):
    from mindspeed_mm.fsdp.utils.device import is_arch35

    if not is_arch35():
        pytest.skip("requires Ascend 950PR&950DT products")
    from mindspeed_mm.fsdp.ops.rmsnorm_gated.rmsnorm_gated_a5 import rmsnorm_gated

    torch.manual_seed(42)
    x = torch.randn(rows, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(128, device="npu", dtype=weight_dtype, requires_grad=True)
    inputs = (x, gate, weight)
    reference_inputs = tuple(value.detach().float().requires_grad_() for value in inputs)
    ref_x, ref_gate, ref_weight = reference_inputs
    normalized = ref_x * torch.rsqrt(ref_x.square().mean(dim=-1, keepdim=True) + 1e-6)
    activated_gate = torch.sigmoid(ref_gate)
    if activation == "silu":
        activated_gate = ref_gate * activated_gate
    expected = normalized * ref_weight * activated_gate
    actual = rmsnorm_gated(x, gate, weight, activation=activation)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, reference_inputs, grad.float())
    # Compare each destination dtype with an independently computed FP32 reference.
    for value, reference in zip((actual,) + actual_grads, (expected,) + expected_grads):
        torch.testing.assert_close(value, reference.to(value.dtype), rtol=0.02, atol=0.02)


@pytest.mark.parametrize('a5', [False, True])
@pytest.mark.parametrize('weight_dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('rows', [0, 65])
def test_cast_policy_and_backward_arity(a5, weight_dtype, rows):
    function, forward, backward = load_operator(a5)
    x = torch.ones(rows, 128, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.ones_like(x, requires_grad=True)
    weight = torch.ones(128, dtype=weight_dtype, requires_grad=True)
    function(x, gate, weight, activation='sigmoid').float().sum().backward()
    assert x.grad.shape == x.shape
    assert gate.grad.shape == gate.shape
    assert weight.grad.shape == weight.shape
    for _, options in forward.calls + backward.calls:
        if a5:
            assert options['FP32_INTERMEDIATES'] is True
        else:
            assert 'FP32_INTERMEDIATES' not in options
        assert options['CAST_WEIGHTED_NORM'] == (not a5 and weight_dtype != torch.float32)
    # The existing default launch policy is unchanged when the new option is omitted.
    expected_rows = (1 if rows == 0 else 2) if a5 else 32
    assert forward.calls[0][1]['BLOCK_M'] == expected_rows
    if rows:
        assert backward.calls[0][1]['SCHEDULE_EARLY'] is a5


def test_inference_default_keeps_existing_cast_policy():
    function, forward, backward = load_operator()
    with torch.no_grad():
        function(torch.ones(4, 128, dtype=torch.bfloat16),
                 torch.ones(4, 128, dtype=torch.bfloat16),
                 torch.ones(128, dtype=torch.bfloat16))
    assert 'FP32_INTERMEDIATES' not in forward.calls[0][1]
    assert forward.calls[0][1]['CAST_WEIGHTED_NORM'] is True
    assert not backward.calls


def test_a5_entry_rejects_other_architecture_before_launch():
    function, forward, backward = load_operator(a5=True, arch35=False)
    with pytest.raises(ValueError, match='requires Ascend 950'):
        function(torch.ones(4, 128), torch.ones(4, 128), torch.ones(128))
    assert not forward.calls and not backward.calls


def test_default_public_signature_has_no_a5_option():
    function, _, _ = load_operator()
    assert 'fp32_intermediates' not in inspect.signature(function).parameters


@pytest.mark.parametrize('arch35', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
def test_model_imports_a5_only_when_supported_and_enabled(monkeypatch, arch35, enabled):
    path = (Path(__file__).resolve().parents[3]
            / 'mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Glm5NextTextRMSNormGated')

    class Input:
        dtype = torch.bfloat16
        device = SimpleNamespace(type='npu')

        def is_contiguous(self):
            return True

    default = SimpleNamespace(_supported_inputs=lambda *args: True, rmsnorm_gated=Mock(return_value='default'))
    a5 = SimpleNamespace(_supported_inputs=lambda *args: True, rmsnorm_gated=Mock(return_value='a5'))
    imports = []
    original_import = builtins.__import__

    def import_operator(name, *args, **kwargs):
        if name.startswith('mindspeed_mm.fsdp.ops.rmsnorm_gated.'):
            imports.append(name)
            return a5 if name.endswith('rmsnorm_gated_a5') else default
        return original_import(name, *args, **kwargs)

    namespace = dict(nn=torch.nn, torch=SimpleNamespace(Tensor=Input, ones=torch.ones,
                     bfloat16=torch.bfloat16, compiler=SimpleNamespace(is_compiling=lambda: False)),
                     IS_NPU_AVAILABLE=True, is_arch35=lambda: arch35, DTensor=(),
                     torch_npu=SimpleNamespace(get_npu_format=lambda tensor: 0))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    model = namespace['Glm5NextTextRMSNormGated'](128, fp32_intermediates=enabled)
    monkeypatch.setattr(builtins, '__import__', import_operator)
    x, gate = Input(), Input()
    selected = 'a5' if arch35 and enabled else 'default'
    assert model.forward(x, gate) == selected
    expected_module = 'rmsnorm_gated_a5' if selected == 'a5' else 'rmsnorm_gated_triton'
    assert imports == ['mindspeed_mm.fsdp.ops.rmsnorm_gated.' + expected_module]
    chosen, unused = (a5, default) if selected == 'a5' else (default, a5)
    chosen.rmsnorm_gated.assert_called_once_with(x, gate, model.weight, 1e-6, 'sigmoid')
    unused.rmsnorm_gated.assert_not_called()
