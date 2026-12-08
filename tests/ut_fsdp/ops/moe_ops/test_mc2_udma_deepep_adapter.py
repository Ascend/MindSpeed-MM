# Copyright 2026 Huawei Technologies Co., Ltd.
"""CPU boundary tests; these do not replace NPU kernel accuracy tests."""
import ast
import atexit
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
UDMA = "mindspeed_mm/fsdp/ops/moe_ops/gemm_mc2_udma.py"


def load_envs():
    spec = importlib.util.spec_from_file_location(
        "_glm_test_envs", ROOT / "mindspeed_mm/fsdp/envs/__init__.py",
        submodule_search_locations=[str(ROOT / "mindspeed_mm/fsdp/envs")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_function(path, name, namespace, class_name=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = tree.body
    if class_name:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("deep_ep", [False, True])
def test_udma_backend_preserves_dispatch_and_combine_contract(deep_ep):
    backend = Mock()
    ns = dict(torch=torch, _USE_DEEPEP=deep_ep, _get_initialized_udma_module=lambda: backend)
    dispatch = load_function(UDMA, "udma_all2allv_gmm_op", ns)
    combine = load_function(UDMA, "udma_gmm_all2allv_op", ns)
    inputs = torch.arange(12).reshape(3, 4).transpose(0, 1)
    weights = torch.empty(2, 3, 7)
    local = torch.tensor([1, 3], dtype=torch.int32)
    remote = torch.tensor([2, 2], dtype=torch.int32)
    dispatch(inputs, weights, local, remote, 2, 2, 4, True)
    call = (backend.alltoallv_gmm if deep_ep else backend.all_to_allv_grouped_mat_mul).call_args
    assert call.kwargs == dict(ep_size=2, expert_num=2, received_rows=4, output_all_to_allv=True)
    torch.testing.assert_close(call.args[0], inputs)
    torch.testing.assert_close(call.args[2], local, check_dtype=False)
    torch.testing.assert_close(call.args[3], remote, check_dtype=False)
    assert call.args[2].dtype == (torch.int64 if deep_ep else torch.int32)
    if deep_ep:
        assert call.args[0].is_contiguous()
    combine(inputs, weights, local, remote, 2, 2, 4)
    call = (backend.gmm_alltoallv if deep_ep else backend.grouped_mat_mul_all_to_allv).call_args
    assert call.kwargs["out"].shape == (4, 7)
    torch.testing.assert_close(call.args[2], local, check_dtype=False)
    torch.testing.assert_close(call.args[3], remote, check_dtype=False)


def test_deepep_initializes_requested_subgroup_once(monkeypatch):
    backend = Mock()
    group = object()
    register = Mock()
    monkeypatch.setattr(atexit, "register", register)
    ns = dict(
        _udma_initialized=False, _USE_DEEPEP=True, _udma_lock=threading.Lock(), _udma_generation=0,
        _load_udma_module=lambda: backend, _get_local_rank=lambda: 3,
        dist=SimpleNamespace(is_initialized=lambda: True, get_rank=lambda *a: 3 if a else 19,
                             get_world_size=lambda *a: 16, ProcessGroup=object,
                             get_process_group_ranks=lambda group: list(range(16, 32))),
        atexit=atexit, destroy_udma_group=Mock(), ModuleType=object,
    )
    load_function(UDMA, "_validate_group_layout", ns)
    initialize = load_function(UDMA, "initialize_udma_group", ns)
    assert initialize(group) is backend
    assert initialize(group) is backend
    with pytest.raises(RuntimeError, match="before changing EP groups"):
        initialize(object())
    backend.init_udma_group.assert_called_once_with(group=group, local_rank=3)
    register.assert_not_called()
    destroy = load_function(UDMA, "destroy_udma_group", ns)
    destroy()
    assert ns["_udma_group"] is None
    assert ns["_udma_initialized"] is False
    assert ns["_udma_generation"] == 2
    backend.destroy_udma_group.assert_called_once()


def test_deepep_init_failure_does_not_mark_ready():
    backend = Mock()
    backend.init_udma_group.side_effect = RuntimeError("initialization failed")
    ns = dict(
        _udma_initialized=False, _udma_group=None, _USE_DEEPEP=True,
        _udma_lock=threading.Lock(), _udma_generation=0,
        _load_udma_module=lambda: backend, _get_local_rank=lambda: 0,
        dist=SimpleNamespace(is_initialized=lambda: True, get_rank=lambda *a: 0,
                             get_world_size=lambda *a: 16, ProcessGroup=object,
                             get_process_group_ranks=lambda group: list(range(16))),
        ModuleType=object,
    )
    load_function(UDMA, "_validate_group_layout", ns)
    initialize = load_function(UDMA, "initialize_udma_group", ns)
    with pytest.raises(RuntimeError, match="initialization failed"):
        initialize(object())
    assert ns["_udma_initialized"] is False
    assert ns["_udma_group"] is None
    assert ns["_udma_generation"] == 0


@pytest.fixture(scope="module")
def cpu_adapter():
    """Execute the full module, isolating NPU detection and op registration names."""
    tree = ast.parse((ROOT / UDMA).read_text(encoding="utf-8"))
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom) and node.module == "mindspeed_mm.fsdp":
            tree.body[index] = ast.Pass()
        if isinstance(node, ast.ImportFrom) and node.module == "mindspeed_mm.fsdp.utils.device":
            tree.body[index] = ast.Assign(targets=[ast.Name(id="IS_NPU_AVAILABLE", ctx=ast.Store())],
                                          value=ast.Constant(value=False))
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name):
                    if decorator.func.id == "custom_op":
                        decorator.args[0].value = decorator.args[0].value.replace(
                            "mindspeed_mm::", "glm53_review_test::")
    ns = {"__name__": "_glm53_review_cpu_adapter", "envs": load_envs()}
    exec(compile(ast.fix_missing_locations(tree), str(ROOT / UDMA), "exec"), ns)
    return ns


@pytest.mark.parametrize("deep_ep", [False, True])
@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("case", ["none", "noncontiguous", "misaligned", "reordered", "nonmember"])
def test_invalid_group_rejected_before_initialization(cpu_adapter, monkeypatch, deep_ep, initialized, case):
    ns = cpu_adapter
    group = None if case == "none" else object()
    bound_group = object() if initialized else None
    ranks = {"noncontiguous": [0, 2], "misaligned": [1, 2], "reordered": [1, 0]}.get(case, [0, 1])
    backend = Mock()
    load_module = Mock(return_value=backend)
    distributed = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=Mock(return_value=-1 if case == "nonmember" else 2),
        get_rank=Mock(side_effect=lambda *args: (-1 if case == "nonmember" else 0)
                      if args else (1 if case == "misaligned" else 0)),
        get_process_group_ranks=Mock(return_value=ranks),
    )
    for key, value in dict(dist=distributed, _USE_DEEPEP=deep_ep, _udma_initialized=initialized,
                           _udma_group=bound_group, _udma_generation=7, _udma_module=backend,
                           _load_udma_module=load_module, _get_local_rank=Mock(return_value=0)).items():
        monkeypatch.setitem(ns, key, value)
    message = ("expert-parallel process group" if case == "none" else
               "member of a nonempty" if case == "nonmember" else "contiguous, EP-size-aligned")
    with pytest.raises(ValueError, match=message):
        ns["initialize_udma_group"](group)
    load_module.assert_not_called()
    backend.init_udma_group.assert_not_called()
    ns["_get_local_rank"].assert_not_called()
    assert ns["_udma_initialized"] is initialized
    assert ns["_udma_group"] is bound_group
    assert ns["_udma_generation"] == 7
    assert ns["_udma_module"] is backend
    if group is None:
        distributed.get_world_size.assert_not_called()
        distributed.get_rank.assert_not_called()
        distributed.get_process_group_ranks.assert_not_called()


@pytest.mark.parametrize("deep_ep", [False, True])
def test_valid_aligned_subgroup_initialization(cpu_adapter, monkeypatch, deep_ep):
    ns = cpu_adapter
    group, backend = object(), Mock()
    distributed = SimpleNamespace(
        is_initialized=lambda: True, get_rank=lambda *args: 3 if args else 19,
        get_world_size=lambda group: 16, get_process_group_ranks=lambda group: list(range(16, 32)),
        get_global_rank=lambda group, rank: 16 + rank, barrier=Mock(),
    )
    register = Mock()
    for key, value in dict(dist=distributed, torch=SimpleNamespace(distributed=distributed,
                           npu=SimpleNamespace(synchronize=Mock())), _USE_DEEPEP=deep_ep,
                           _udma_initialized=False, _udma_group=None, _udma_generation=0,
                           _load_udma_module=lambda: backend, _get_local_rank=lambda: 3,
                           atexit=SimpleNamespace(register=register)).items():
        monkeypatch.setitem(ns, key, value)
    monkeypatch.setenv("UDMA_MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("UDMA_MASTER_PORT", "29761")
    assert ns["initialize_udma_group"](group) is backend
    assert ns["initialize_udma_group"](group) is backend
    if deep_ep:
        backend.init_udma_group.assert_called_once_with(group=group, local_rank=3)
        assert ns["_udma_group"] is group
        assert ns["_udma_generation"] == 1
        register.assert_not_called()
    else:
        backend.init_udma_group.assert_called_once_with(
            rank=3, world_size=16, local_rank=3, init_method="tcp://127.0.0.1:29761")
        register.assert_called_once_with(ns["destroy_udma_group"])
    assert ns["_udma_initialized"] is True


@pytest.mark.parametrize("deep_ep", [False, True])
@pytest.mark.parametrize("direction", ["dispatch", "combine"])
def test_registered_ops_and_autograd_match_cpu_grouped_matmul(cpu_adapter, monkeypatch, deep_ep, direction):
    """EP1 arithmetic stand-in checks the actual wrappers; it does not test HCCL."""
    ns = cpu_adapter

    def grouped(x, w, counts):
        pieces = x.split(counts.tolist())
        return torch.cat([piece @ weight for piece, weight in zip(pieces, w)])

    def dispatch(x, w, local, remote, **kwargs):
        assert kwargs["output_all_to_allv"] is True
        assert kwargs["received_rows"] == 3
        return grouped(x, w, remote), x.clone()

    def combine(x, w, local, remote, **kwargs):
        kwargs["out"].copy_(grouped(x, w, local))
        return kwargs["out"]

    def weight_grad(x, dy, counts):
        return torch.stack([a.T @ b for a, b in zip(x.split(counts.tolist()), dy.split(counts.tolist()))])

    backend = SimpleNamespace(alltoallv_gmm=dispatch, all_to_allv_grouped_mat_mul=dispatch,
                              gmm_alltoallv=combine, grouped_mat_mul_all_to_allv=combine)
    group = object()
    for key, value in {"_USE_DEEPEP": deep_ep, "_udma_module": backend,
                       "_udma_group": group,
                       "_udma_initialized": True, "_validate_group": lambda group: (1, 0),
                       "_grouped_weight_grad": weight_grad}.items():
        monkeypatch.setitem(ns, key, value)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    x = (torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10).requires_grad_()
    w = (torch.arange(40, dtype=torch.float32).reshape(2, 4, 5) / 10).requires_grad_()
    x_ref, w_ref = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    key = "all2all_grouped_matmul" if direction == "dispatch" else "grouped_matmul_all2all"
    row_arg = {"received_rows": 3} if direction == "dispatch" else {"output_rows": 3}
    actual = ns[key](x, w, group, counts, counts, **row_arg)
    expected = grouped(x_ref, w_ref, counts)
    gradient = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 10
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)


@pytest.mark.parametrize("value, expected", [(None, "cann"), ("cann", "cann"), ("deepep", "deepep")])
def test_backend_selection_default_and_explicit(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MM_UDMA_BACKEND", raising=False)
    else:
        monkeypatch.setenv("MM_UDMA_BACKEND", value)
    select = load_function(UDMA, "_get_udma_backend", dict(envs=load_envs()))
    assert select() == expected


@pytest.mark.parametrize("value", ["", "1", "deeepep", "DEEPEP"])
def test_invalid_backend_fails_explicitly(monkeypatch, value):
    monkeypatch.setenv("MM_UDMA_BACKEND", value)
    select = load_function(UDMA, "_get_udma_backend", dict(envs=load_envs()))
    with pytest.raises(ValueError, match="MM_UDMA_BACKEND"):
        select()


@pytest.mark.parametrize("deep_ep, a5", [(False, False), (True, True), (True, False)])
def test_backend_module_loading_and_device_guard(deep_ep, a5):
    backend = Mock()
    importer = Mock(return_value=backend)
    name = "deep_ep_experimental.ep_gmm_fused" if deep_ep else "ops_transformer_catccos_udma"
    namespace = dict(_udma_module=None, _USE_DEEPEP=False,
                     _get_udma_backend=lambda: "deepep" if deep_ep else "cann",
                     is_arch35=lambda: a5, importlib=SimpleNamespace(import_module=importer), ModuleType=object)
    load = load_function(UDMA, "_load_udma_module", namespace)
    if deep_ep and not a5:
        with pytest.raises(RuntimeError, match="supported only on Ascend 950PR"):
            load()
        importer.assert_not_called()
    else:
        assert load() is backend
        assert load() is backend
        importer.assert_called_once_with(name)


@pytest.mark.parametrize("value", [None, "cann", "deepep", "", "invalid"])
def test_real_module_import_defers_selection_and_loads_correct_backend(value):
    # Isolate only the heavyweight parent initializers. The adapter, env registry,
    # device utility and custom-op registration execute unmodified in a fresh process.
    code = r'''
import importlib, os, sys, types
from pathlib import Path
root = Path(sys.argv[1])
for name in ("mindspeed_mm", "mindspeed_mm.fsdp", "mindspeed_mm.fsdp.ops"):
    package = types.ModuleType(name)
    package.__path__ = [str(root.joinpath(*name.split(".")))]
    sys.modules[name] = package
module = importlib.import_module("mindspeed_mm.fsdp.ops.moe_ops.gemm_mc2_udma")
assert module._udma_module is None
assert module._udma_initialized is False
value = os.environ.get("MM_UDMA_BACKEND", "cann")
requested = []
backend = object()
def capture(name):
    requested.append(name)
    return backend
module.is_arch35 = lambda: True
module.importlib = types.SimpleNamespace(import_module=capture)
if value not in ("cann", "deepep"):
    try:
        module._load_udma_module()
    except ValueError as exc:
        assert "MM_UDMA_BACKEND" in str(exc)
    else:
        raise AssertionError("invalid backend accepted")
    assert not requested
else:
    assert module._load_udma_module() is backend
    assert module._load_udma_module() is backend
    expected = "deep_ep_experimental.ep_gmm_fused" if value == "deepep" else "ops_transformer_catccos_udma"
    assert requested == [expected], requested
'''
    environment = dict(os.environ)
    environment.pop("MM_UDMA_BACKEND", None)
    if value is not None:
        environment["MM_UDMA_BACKEND"] = value
    result = subprocess.run([sys.executable, "-c", code, str(ROOT)], env=environment,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_deepep_rejects_wrong_group_before_communication():
    group = object()
    namespace = dict(dist=SimpleNamespace(ProcessGroup=object), _USE_DEEPEP=True,
                     _udma_group=group, _udma_initialized=True)
    validate = load_function(UDMA, "_validate_group", namespace)
    with pytest.raises(RuntimeError, match="currently initialized EP group"):
        validate(object())
    namespace["_udma_initialized"] = False
    with pytest.raises(RuntimeError, match="currently initialized EP group"):
        validate(group)


@pytest.mark.parametrize("direction", ["dispatch", "combine"])
@pytest.mark.parametrize("change", ["destroy", "reinitialize", "switch"])
def test_deepep_backward_rejects_stale_domain(cpu_adapter, monkeypatch, direction, change):
    namespace = cpu_adapter
    group = object()
    for key, value in dict(_USE_DEEPEP=True, _udma_group=group, _udma_generation=1,
                           _udma_initialized=True).items():
        monkeypatch.setitem(namespace, key, value)
    ctx = SimpleNamespace(udma_group=group, udma_generation=1)
    if change == "destroy":
        monkeypatch.setitem(namespace, "_udma_initialized", False)
    elif change == "reinitialize":
        monkeypatch.setitem(namespace, "_udma_generation", 3)
    else:
        monkeypatch.setitem(namespace, "_udma_group", object())
    cls = "AllToAllGroupedMatmul" if direction == "dispatch" else "GroupedMatmulAllToAll"
    with pytest.raises(RuntimeError, match="domain changed after forward"):
        namespace[cls].backward(ctx, torch.ones(1), None)
