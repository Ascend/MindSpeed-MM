# Copyright 2026 Huawei Technologies Co., Ltd.
"""Keep preloaded pixel storage alive without changing autograd results."""
import ast
from pathlib import Path
import weakref

import pytest
import torch


def load_retain():
    path = (Path(__file__).resolve().parents[4]
            / "mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "_retain_vision_inputs_until_backward")
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[node.name]


@pytest.mark.parametrize("retain_graph", [False, True])
def test_pixel_reference_released_only_after_final_backward(retain_graph):
    retain = load_retain()
    x = torch.tensor(3.0, requires_grad=True)
    output = x.square()
    pixels = torch.ones(4, 8)
    reference = weakref.ref(pixels)
    retain(output, pixels, None)
    del pixels
    assert reference() is not None
    observed = []
    x.register_hook(lambda grad: observed.append(reference() is not None))
    output.backward(retain_graph=retain_graph)
    torch.testing.assert_close(x.grad, torch.tensor(6.0))
    if retain_graph:
        assert reference() is not None
        output.backward()
        torch.testing.assert_close(x.grad, torch.tensor(12.0))
    assert all(observed)
    assert reference() is None


@pytest.mark.parametrize("output", [None, torch.tensor(3.0)])
def test_no_reference_retained_without_backward(output):
    pixels = torch.ones(4, 8)
    reference = weakref.ref(pixels)
    load_retain()(output, pixels)
    del pixels
    assert reference() is None


@pytest.mark.parametrize("custom_loss", [False, True])
def test_ordinary_lm_head_keeps_pixels_for_either_loss(custom_loss):
    # Execute the actual model's retention block with both returned outputs.
    path = (Path(__file__).resolve().parents[4]
            / "mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "Glm5NextForConditionalGeneration")
    forward = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    block = next(node for node in forward.body if isinstance(node, ast.If)
                 and "retain_vision_inputs_until_backward" in ast.unparse(node.test))
    from types import SimpleNamespace

    x = torch.tensor(3.0, requires_grad=True)
    logits = x.square()
    loss = logits * 2
    pixels = torch.ones(4, 8)
    reference = weakref.ref(pixels)
    namespace = dict(self=SimpleNamespace(training=True, config=SimpleNamespace(
        retain_vision_inputs_until_backward=True)), is_arch35=lambda: True,
        _retain_vision_inputs_until_backward=load_retain(), logits=logits, loss=loss,
        pixel_values=pixels, pixel_values_videos=None)
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec"), namespace)
    namespace.clear()
    del pixels
    if custom_loss:
        del loss
        loss = logits * 3
    assert reference() is not None
    observed = []
    x.register_hook(lambda grad: observed.append(reference() is not None))
    loss.backward()
    assert observed == [True]
    assert reference() is None
