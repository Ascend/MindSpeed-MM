# Copyright 2026 Huawei Technologies Co., Ltd.
"""CPU tests for the DeepEP UDMA adapter, with no DeepEP wheel or NPU required."""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ADAPTER = Path(__file__).resolve().parents[4] / "mindspeed_mm/fsdp/ops/moe_ops/gemm_mc2_udma.py"
PACKAGE = "deep_ep_experimental"
EXTENSION = f"{PACKAGE}.ep_gmm_fused"


@pytest.fixture(scope="module")
def adapter():
    # Register real custom ops in a test namespace so other FSDP tests can load
    # the production module in the same pytest process.
    register = torch.library.custom_op

    def register_test_op(name, **kwargs):
        return register(name.replace("mindspeed_mm::", "test_mc2_udma::"), **kwargs)

    device = ModuleType("mindspeed_mm.fsdp.utils.device")
    device.IS_NPU_AVAILABLE = False
    spec = importlib.util.spec_from_file_location("_test_mc2_udma_adapter", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, device.__name__, device)
        mp.setitem(sys.modules, PACKAGE, None)
        mp.setitem(sys.modules, EXTENSION, None)
        mp.setattr(torch.library, "custom_op", register_test_op)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def backend(adapter, monkeypatch):
    # Supply the actual import path and only the four DeepEP entry points.
    package = ModuleType(PACKAGE)
    package.__path__ = []
    extension = ModuleType(EXTENSION)
    for name in ("init_udma_group", "destroy_udma_group", "alltoallv_gmm", "gmm_alltoallv"):
        setattr(extension, name, Mock(name=name))
    package.ep_gmm_fused = extension
    monkeypatch.setitem(sys.modules, PACKAGE, package)
    monkeypatch.setitem(sys.modules, EXTENSION, extension)
    monkeypatch.setattr(adapter, "_active_ep_group", None)
    return extension


@pytest.mark.parametrize("missing", [PACKAGE, EXTENSION])
def test_missing_deepep_only_fails_when_udma_is_used(adapter, monkeypatch, missing):
    package = ModuleType(PACKAGE)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, PACKAGE, None if missing == PACKAGE else package)
    monkeypatch.delitem(sys.modules, EXTENSION, raising=False)
    adapter.destroy_udma_group()
    with pytest.raises(ImportError, match="UDMA EP-MC2 requires a DeepEP build") as error:
        adapter.initialize_udma_group(object())
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name in (PACKAGE, EXTENSION)


def test_unrelated_import_error_is_preserved(adapter, monkeypatch, tmp_path):
    package = tmp_path / PACKAGE
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "ep_gmm_fused.py").write_text("import _missing_udma_test_dependency\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, PACKAGE, raising=False)
    monkeypatch.delitem(sys.modules, EXTENSION, raising=False)
    try:
        with pytest.raises(ModuleNotFoundError) as error:
            adapter.initialize_udma_group(object())
        assert error.value.name == "_missing_udma_test_dependency"
    finally:
        sys.modules.pop(PACKAGE, None)


def test_group_lifecycle(adapter, backend):
    group, other = object(), object()
    with pytest.raises(ValueError, match="expert-parallel process group"):
        adapter.initialize_udma_group(None)
    backend.init_udma_group.assert_not_called()
    adapter.initialize_udma_group(group)
    adapter.initialize_udma_group(group)
    with pytest.raises(RuntimeError, match="different EP group"):
        adapter.initialize_udma_group(other)
    backend.init_udma_group.assert_called_once_with(group=group)

    adapter.destroy_udma_group()
    adapter.destroy_udma_group()
    backend.destroy_udma_group.assert_called_once_with()
    adapter.initialize_udma_group(other)
    backend.init_udma_group.assert_called_with(group=other)


def test_initialization_can_retry_after_backend_error(adapter, backend):
    group = object()
    backend.init_udma_group.side_effect = [RuntimeError("initialization failed"), None]
    with pytest.raises(RuntimeError, match="initialization failed"):
        adapter.initialize_udma_group(group)
    adapter.destroy_udma_group()
    backend.destroy_udma_group.assert_not_called()
    adapter.initialize_udma_group(group)
    adapter.destroy_udma_group()
    backend.destroy_udma_group.assert_called_once_with()


@pytest.mark.parametrize("ranks", [[0, 2], [1, 2], [1, 0]])
def test_invalid_group_layout_rejected_before_dispatch(adapter, backend, monkeypatch, ranks):
    dist = SimpleNamespace(get_world_size=lambda group: 2, get_rank=lambda *args: 0 if args else ranks[0],
                           get_process_group_ranks=lambda group: ranks)
    monkeypatch.setattr(adapter, "dist", dist)
    with pytest.raises(ValueError, match="contiguous, EP-size-aligned"):
        adapter.all2all_grouped_matmul(torch.ones(2, 3), torch.ones(2, 3, 4), object(),
                                      torch.ones(2, dtype=torch.int64), torch.ones(2, dtype=torch.int64))
    backend.alltoallv_gmm.assert_not_called()


@pytest.mark.parametrize("return_permuted", [False, True])
def test_dispatch_and_combine_contract(adapter, backend, return_permuted):
    inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    weights = torch.ones(2, 3, 7)
    local, remote = torch.tensor([1, 3]), torch.tensor([2, 1])
    result = inputs.new_ones((3, 7))
    permuted = inputs[:3].clone()
    backend.alltoallv_gmm.return_value = (result, permuted) if return_permuted else result
    output, aux = adapter.udma_all2allv_gmm_op(inputs, weights, local, remote, 2, 2, 3, return_permuted)
    call = backend.alltoallv_gmm.call_args
    assert call.kwargs == dict(ep_size=2, expert_num=2, received_rows=3, output_all_to_allv=return_permuted)
    assert call.args[0].is_contiguous()
    for actual, expected in zip(call.args, (inputs, weights, local, remote), strict=True):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(output, result)
    torch.testing.assert_close(aux, permuted if return_permuted else inputs.new_empty((0, 3)))

    backend.gmm_alltoallv.side_effect = lambda *args, out, **kwargs: out.fill_(2)
    received = inputs[:3]
    output = adapter.udma_gmm_all2allv_op(received, weights, local, remote, 2, 2, 4)
    call = backend.gmm_alltoallv.call_args
    assert call.kwargs["ep_size"] == 2 and call.kwargs["expert_num"] == 2
    assert call.kwargs["out"].shape == (4, 7)
    assert call.args[0].is_contiguous()
    for actual, expected in zip(call.args, (received, weights, local, remote), strict=True):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(output, inputs.new_full((4, 7), 2))


@pytest.mark.parametrize("direction", ["dispatch", "combine"])
@pytest.mark.parametrize("reuse_rows", [False, True])
def test_registered_ops_and_autograd_match_cpu_grouped_matmul(adapter, backend, monkeypatch, direction, reuse_rows):
    def grouped(x, w, counts):
        return torch.cat([piece @ weight for piece, weight in zip(x.split(counts.tolist()), w, strict=True)])

    def dispatch(x, w, local, remote, *, received_rows, output_all_to_allv, **kwargs):
        assert received_rows == 3 and output_all_to_allv
        return grouped(x, w, remote), x.clone()

    def combine(x, w, local, remote, *, out, **kwargs):
        return out.copy_(grouped(x, w, local))

    def weight_grad(x, dy, counts):
        return torch.stack([a.T @ b for a, b in zip(x.split(counts.tolist()), dy.split(counts.tolist()), strict=True)])

    backend.alltoallv_gmm.side_effect = dispatch
    backend.gmm_alltoallv.side_effect = combine
    monkeypatch.setattr(adapter, "_validate_group", lambda group: (1, 0))
    monkeypatch.setattr(adapter, "_grouped_weight_grad", weight_grad)
    counts = torch.tensor([1, 2])
    x = (torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10).requires_grad_()
    w = (torch.arange(40, dtype=torch.float32).reshape(2, 4, 5) / 10).requires_grad_()
    x_ref, w_ref = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    if direction == "dispatch":
        op, arg = adapter.all2all_grouped_matmul, "received_rows"
    else:
        op, arg = adapter.grouped_matmul_all2all, "output_rows"
    actual = op(x, w, object(), counts, counts, **({arg: 3} if reuse_rows else {}))
    expected = grouped(x_ref, w_ref, counts)
    gradient = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 10
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)
