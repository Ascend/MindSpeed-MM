"""Regression tests for activation offload plan selection (no device allocation)."""

import logging

import pytest
import torch

from mindspeed_mm.fsdp.features.memory.async_offload import get_offload_modules


@pytest.fixture
def model():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
    model.optional = None
    return model


@pytest.mark.parametrize(
    "plan,expected",
    [
        ([], []),
        (["layers.{*}"], ["layers.0", "layers.1", "layers.2"]),
        (["layers.{*}", "layers.{*}"], ["layers.0", "layers.1", "layers.2"]),
        (["layers.1", "layers.{*}"], ["layers.1", "layers.0", "layers.2"]),
        (["layers.{*}", "layers.1"], ["layers.0", "layers.1", "layers.2"]),
        (["layers.1", "layers.1"], ["layers.1"]),
        (["optional.{*}", "layers.0"], ["layers.0"]),
    ],
)
def test_unique_modules_preserve_first_match_order(model, plan, expected):
    selected = get_offload_modules(model, plan)

    assert [entry[0] for entry in selected] == expected
    assert [entry[2] for entry in selected] == list(range(len(expected)))
    assert [entry[3] for entry in selected] == [len(expected)] * len(expected)
    for name, module, _, _ in selected:
        assert module is model.get_submodule(name)


def test_invalid_wildcard_path_warns_and_keeps_valid_modules(model, caplog, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    with caplog.at_level(logging.WARNING):
        selected = get_offload_modules(model, ["missing.layers.{*}", "layers.0"])

    assert [entry[0] for entry in selected] == ["layers.0"]
    assert selected[0][2:] == [0, 1]
    assert "Skip plan missing.layers.{*}" in caplog.text
    assert "Attribute error" in caplog.text
