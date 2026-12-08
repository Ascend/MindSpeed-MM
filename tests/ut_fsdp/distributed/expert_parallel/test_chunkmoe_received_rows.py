# Copyright 2026 Huawei Technologies Co., Ltd.
"""CPU boundary tests; these do not replace NPU kernel accuracy tests."""
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]


def load_function(path, name, namespace, class_name=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = tree.body
    if class_name:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("reuse_received_rows", [False, True])
def test_chunkmoe_received_rows_is_opt_in(balanced, reuse_received_rows):
    # Execute the routing prefix with real tensors, then stop at the first GEMM.
    class ReachedGemm(Exception):
        pass

    repeat = Mock(wraps=torch.repeat_interleave)
    fake_torch = SimpleNamespace(Tensor=torch.Tensor, int32=torch.int32,
                                 arange=torch.arange, repeat_interleave=repeat)
    def gemm(*args, **kwargs):
        raise ReachedGemm
    ns = dict(torch=fake_torch, Optional=Optional, Callable=Callable,
              dist=SimpleNamespace(ProcessGroup=object, get_world_size=lambda _: 2),
              FORCE_EP_BALANCE=balanced, permute=lambda x, *a, **kw: (x, None), grouped_matmul=gemm)
    function = load_function("mindspeed_mm/fsdp/distributed/expert_parallel/ep_chunkmoe.py",
                             "post_dispatch_pre_combine", ns)
    with pytest.raises(ReachedGemm):
        function(torch.ones(5, 3), 4, torch.tensor([0, 3, 1, 1]), torch.tensor([1, 4]),
                 None, None, ep_group=object(), reuse_received_rows=reuse_received_rows)
    if balanced or reuse_received_rows:
        assert repeat.call_args.kwargs["output_size"] == 5
    else:
        assert "output_size" not in repeat.call_args.kwargs
