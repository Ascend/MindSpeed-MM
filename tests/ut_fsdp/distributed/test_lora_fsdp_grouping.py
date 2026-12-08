"""Verify that parent FSDP groups manage LoRA parameters directly."""

from types import SimpleNamespace

import torch

from mindspeed_mm.fsdp.distributed import fully_shard_parallel as fsdp_parallel
from mindspeed_mm.fsdp.params.parallel_args import FSDPPlanConfig


def test_lora_modules_are_not_independently_sharded(monkeypatch):
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2)})
    model.block.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2)})
    sharded_modules = []

    def record_fully_shard(module, **kwargs):
        sharded_modules.append(module)

    monkeypatch.setattr(fsdp_parallel, "fully_shard", record_fully_shard)
    training_config = SimpleNamespace(lora=SimpleNamespace(enable=True))

    result = fsdp_parallel.fully_shard_parallel_modules(
        model,
        fsdp_mesh=object(),
        fsdp_plan=FSDPPlanConfig(apply_modules=["block"]),
        training_config=training_config,
    )

    assert result is model
    assert sharded_modules == [model.block, model]
