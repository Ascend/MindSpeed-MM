# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from typing import Dict, Any, Callable, Optional
import time

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state
from mindspeed_mm.fsdp.utils.device import (
    get_memory_reserved,
    get_max_memory_reserved,
    get_memory_allocated,
    get_max_memory_allocated,
)
from mindspeed_mm.fsdp.log import print_rank

from .constants import AVG_PER_STEP_TOKEN_NUM, GLOBAL_STEP_TOKEN_NUM
from .device import get_device_type, get_torch_device


logger = logging.getLogger(__name__)


def _get_no_placement_patterns(model) -> list:
    """read patterns from model to declare host-resident parameters."""
    return list(getattr(model, "_no_placement_params", None) or [])


def is_host_resident_param(model, name: str) -> bool:
    """Whether parameter ``name`` is declared host-resident by ``model._no_placement_params``."""
    return any(name.endswith(pattern) for pattern in _get_no_placement_patterns(model))


def get_host_resident_params(model, recurse: bool = True) -> list:
    """``(name, parameter)`` of every parameter declared host-resident by the model."""
    return [
        (name, param)
        for name, param in model.named_parameters(recurse=recurse)
        if is_host_resident_param(model, name)
    ]


def to_empty_if_needed(
    model,
    device: torch.device | str | int | None,
    recurse: bool = True,
    only_meta: bool = False,
    buffer_device: torch.device | str | int | None = None,
):
    """Move parameters/buffers toward ``device`` without copying storage when already there.

    Args:
        device: Target device for parameters.
        recurse: Whether to descend into submodules.
        only_meta: True handles only meta tensors (build-time weight-loading
            flow); False handles every wrong-device parameter (pre-training
            FSDP2 materialization flow).
        buffer_device: Buffer placement policy. ``None`` (default) is the
            legacy policy: CPU buffers move to ``get_device_type()`` regardless
            of ``device`` (FSDP2 CPU-offload keeps buffers such as RoPE
            ``inv_freq`` on the compute device); other buffers stay. A concrete
            device materializes/moves meta or wrong-device buffers to it.
    Behavior Scenarios (ACC = accelerator returned by ``get_device_type()``):
        Scenario 1: Meta initialization + CPU offload (e.g., FSDP2 with offload_to_cpu=True)
            defaults: only_meta=False, buffer_device=None
        -------------------------------------------------------------------------
          - Parameters:               Meta => CPU
          - Buffers:                  ACC => ACC (meta buffers stay meta)
          - Tensors(eg. inv_freq):    CPU => ACC

        Scenario 2: Meta initialization only (no CPU offload)
            defaults: only_meta=False, buffer_device=None
        -------------------------------------------------------------------------
          - Parameters:               Meta => ACC
          - Buffers:                  ACC => ACC (meta buffers stay meta)
          - Tensors(eg. inv_freq):    CPU => ACC

        Scenario 3: Build-time weight loading (e.g., ``setup_module_weights``)
            only_meta=True, buffer_device=device
        -------------------------------------------------------------------------
          - Meta Parameters:          Meta => device (default CPU)
          - Meta Buffers:             Meta => device
          - Non-meta tensors:         untouched (same object, no copy)

    """
    device = torch.empty((), device=device).device
    # Parameters vocabulary parallelism already placed (the host table) must not be moved here.
    placed_ids = {id(param) for _, param in get_host_resident_params(model, recurse=recurse)}

    def _replace_tensor(t):
        # Case 1: This is a trainable parameter (subclass of torch.Tensor with requires_grad)
        if isinstance(t, torch.nn.Parameter):
            if id(t) in placed_ids:
                return t
            if only_meta and not t.is_meta:
                return t
            return torch.empty_like(t, device=device) if t.device != device else t
        # Case 2: This is a buffer or regular tensor (non-parameter)
        if buffer_device is None:
            # Legacy policy: we do not offload buffer to cpu when enable FSDP2 offload_to_cpu function.
            return t.to(device=get_device_type()) if t.device == torch.device('cpu') else t
        if only_meta and not t.is_meta:
            return t
        buffer_target = torch.empty((), device=buffer_device).device
        return torch.empty_like(t, device=buffer_target) if t.device != buffer_target else t

    return model._apply(_replace_tensor, recurse=recurse)


def setup_module_weights(
    module,
    ckpt_path: Optional[str],
    load_fn: Callable[[], bool],
    init_fn: Optional[Callable] = None,
    device: str = "cpu",
):
    """Materialize a module and load pretrained weights via ``load_fn``, falling back to ``init_fn`` random init; returns True when pretrained weights were loaded."""
    # Build-time weight-loading flow: materialize only meta tensors (params AND buffers)
    # onto ``device`` (default CPU), required before ``load_state_dict`` inside ``init_empty_weights``.
    to_empty_if_needed(module, device, only_meta=True, buffer_device=device)

    loaded = False
    if ckpt_path is not None:
        loaded = load_fn()

    if not loaded and init_fn is not None:
        init_fn()

    return loaded


def tensor_to_dtensor(t: torch.Tensor, device_mesh, placements):
    """Convert a full tensor replicated on each mesh rank to the target DTensor layout."""
    replicate = [Replicate() for _ in range(device_mesh.ndim)]
    # Wrap each rank's full local tensor as a replicated DTensor without changing its data layout.
    ori_dtensor = DTensor.from_local(local_tensor=t, device_mesh=device_mesh, placements=replicate)
    # Convert the replicated DTensor to the requested placements.
    new_dtensor = ori_dtensor.redistribute(device_mesh=device_mesh, placements=placements)
    return new_dtensor


def tensor_to_dtensor_local(t: torch.Tensor, device_mesh, placements):
    """Extract the current rank's local shard from a full tensor."""
    from torch.distributed.tensor.placement_types import _StridedShard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    if device_mesh.get_coordinate() is None:
        raise ValueError("Current rank is outside the target parameter mesh")
    placements = list(placements)
    for axis, placement in enumerate(placements):
        if isinstance(placement, _StridedShard) and device_mesh.size(axis) == 1:
            placements[axis] = Replicate()

    # The expert mesh is (efsdp, ep) or (edp, efsdp, ep), with EDP replicated.
    # This strided-shard branch identifies E-FSDP and EP by position. A mesh
    # with the last two axes swapped would need separate validation.
    has_replica = len(placements) == 3 and isinstance(placements[0], Replicate)
    if len(placements) == 2 or has_replica:
        efsdp, ep = placements[-2:]
        if isinstance(efsdp, _StridedShard):
            ep_axis = len(placements) - 1
            shards_experts = efsdp.dim == 0 and type(ep) is Shard and ep.dim == 0
            if not shards_experts or efsdp.split_factor != device_mesh.size(ep_axis):
                raise ValueError(f"Unsupported strided placements for full-tensor loading: {placements}")

            # The last EP group may be shorter. Use its actual length for the E-FSDP split.
            efsdp_name, ep_name = device_mesh.mesh_dim_names[-2:]
            ep_sizes, ep_offsets = compute_local_shape_and_global_offset(
                t.shape, device_mesh[ep_name], (ep,)
            )
            t = t.narrow(0, ep_offsets[0], ep_sizes[0])
            device_mesh = device_mesh[efsdp_name]
            placements = [Shard(0)]

    if any(type(p) not in (Replicate, Shard) for p in placements):
        raise ValueError(f"Expected a rectangular shard for full-tensor loading: {placements}")
    sizes, offsets = compute_local_shape_and_global_offset(t.shape, device_mesh, placements)
    slices = []
    for offset, size in zip(offsets, sizes):
        slices.append(slice(offset, offset + size))
    return t[tuple(slices)]


def _precreate_dtensor_rng_tracker(model, seed: Optional[int] = None):
    """Pre-create the DTensor RNG tracker so that DTensor random ops never
    trigger a world-group collective during weight initialization.

    Background: after ``fully_shard``, parameters are ``DTensor``s. In-place
    random init ops such as ``module.weight.data.normal_()`` go through
    DTensor dispatch (``torch.distributed.tensor._dispatch.OpDispatcher``).
    On the first DTensor random op, torch lazily constructs the global
    ``OffsetBasedRNGTracker`` with ``run_state_sync=True`` (default), whose
    constructor executes ``dist.broadcast(rng_state, 0)`` on the *default*
    (world) process group (see ``torch/distributed/tensor/_random.py``).
    That broadcast blocks until every world rank reaches its first DTensor
    random op, so any straggler or interleaving with other world-group
    collectives (checkpoint broadcast, barriers, ...) deadlocks the cluster;
    large clusters make this window likely to be hit.

    Constructing the tracker here with ``manual_seed`` uses
    ``run_state_sync=False`` (no broadcast) and seeds it with a rank-agreed
    value, keeping torch's per-shard RNG offset semantics (replicas of the
    same shard stay identical, distinct shards get distinct random streams).

    Args:
        model: Model whose DTensor params provide the device mesh.
        seed: Rank-agreed base seed. Must be identical on all ranks
            (e.g. the training ``seed`` config). Defaults to
            ``torch.initial_seed()`` (only valid if all ranks seeded
            identically, e.g. via ``seed_all``).
    """
    try:
        from torch.distributed.tensor import _random as dtensor_random
    except ImportError:
        try:
            from torch.distributed._tensor import _random as dtensor_random  # torch < 2.7
        except ImportError:
            return
    if dtensor_random._rng_tracker is not None:
        # Already created elsewhere (possibly by another sub-model); reuse it.
        return
    dtensor_param = next(
        (p for p in model.parameters() if isinstance(p, DTensor)), None
    )
    if dtensor_param is None:
        return
    if not dtensor_random.is_rng_supported_mesh(dtensor_param.device_mesh):
        return
    if seed is None:
        seed = torch.initial_seed()
    # manual_seed creates OffsetBasedRNGTracker(mesh, run_state_sync=False)
    # and sets the parallel seed: no broadcast, deterministic shard offsets.
    dtensor_random.manual_seed(seed, dtensor_param.device_mesh)
    print_rank(
        logger.info,
        f"[DTensorRNG] Pre-created DTensor RNG tracker before weight init "
        f"(seed={seed}, no world-group broadcast).",
    )


def init_model_weights(model, seed: Optional[int] = None):
    post_init_modules = []

    def _pre_init_weights():
        # Find the parameters that cannot be initialized with Dtensor type, restore full_tensor, and then shard after initialization is complete
        for name, module in model.named_modules():
            setattr(module, "_is_initialized", False)
            if getattr(module, "_is_hf_initialized", False):
                module._is_hf_initialized = False
            if isinstance(module, torch.nn.Embedding) and module.padding_idx is not None:
                post_init_modules.append([name, module.weight.data.device_mesh, module.weight.data.placements])
                full_weight = torch.empty(module.weight.data.shape, device=module.weight.device)
                module.weight = torch.nn.Parameter(full_weight, requires_grad=module.weight.requires_grad)

    def _post_init_weights():
        if not post_init_modules:
            return

        for post_init_name, device_mesh, placements in post_init_modules:
            for name, module in model.named_modules():
                if name != post_init_name:
                    continue
                if isinstance(module, torch.nn.Embedding) and module.padding_idx is not None:
                    dtensor = tensor_to_dtensor(module.weight.data, device_mesh, placements)
                    module.weight = torch.nn.Parameter(dtensor, requires_grad=module.weight.requires_grad)

    _precreate_dtensor_rng_tracker(model, seed)
    _pre_init_weights()
    model.init_weights()
    _post_init_weights()


def move_to_device(batch: Dict[str, Any], float_dtype: str = None, non_blocking=False):
    new_batch = dict()
    device = torch.device(get_device_type(), torch.accelerator.current_device())
    for k, v in batch.items():
        if k in [AVG_PER_STEP_TOKEN_NUM, GLOBAL_STEP_TOKEN_NUM]:
            new_batch[k] = v.to(device=device, non_blocking=non_blocking)
        elif isinstance(v, torch.Tensor):
            dtype = float_dtype if torch.is_floating_point(v) else None
            new_batch[k] = v.to(device=device, dtype=dtype, non_blocking=non_blocking)
        elif isinstance(v, list) and all(isinstance(t, torch.Tensor) for t in v):
            new_batch[k] = [t.to(device=device,
                            dtype=float_dtype if torch.is_floating_point(t) else None, non_blocking=non_blocking)
                        for t in v]
        elif isinstance(v, dict):
            new_batch[k] = move_to_device(v, float_dtype=float_dtype, non_blocking=non_blocking)
        elif isinstance(v, (bool, int, float, str)) or v is None:
            new_batch[k] = v
    return new_batch


def get_time(barrier=False):
    if barrier:
        torch.distributed.barrier()
    get_torch_device().synchronize()
    return time.time()


def is_npu_available():
    try:
        import torch_npu
        return torch_npu.npu.is_available()
    except ImportError:
        return False


def configure_hsdp_gradient_sync(model, is_last_step: bool):
    """
    Configure gradient synchronization strategy for HSDP (Hierarchical Sharded Data Parallel).

    In HSDP sharding, by default, gradients are AllReduced across different FSDP domains
    during every backward pass. However, this is redundant as synchronization is only
    required once before `optimizer.step`.

    This function optimizes communication overhead by controlling:
    1. set_requires_all_reduce: Sets if the module should all-reduce gradients.
        This can be used to implement gradient accumulation with only reduce-scatter but not all-reduce for HSDP.
    2. set_is_last_backward: Sets whether the next backward is the last one. On the last backward,
        FSDP waits on pending gradient reduction and clears internal data data structures for backward prefetching.
        This can be useful for microbatching.

    Args:
        model: The model wrapped with fully_shard (FSDP2).
        is_last_step (bool): Whether the current step is the last in the gradient accumulation cycle.
    """
    model.set_is_last_backward(is_last_step)
    model.set_requires_all_reduce(is_last_step)


def report_memory(name):
    """Simple memory report."""
    mega_bytes = 1024.0 * 1024.0
    string = name + ' memory (MB)'
    string += ' | allocated: {}'.format(
        get_memory_allocated() / mega_bytes)
    string += ' | max allocated: {}'.format(
        get_max_memory_allocated() / mega_bytes)
    string += ' | reserved: {}'.format(
        get_memory_reserved() / mega_bytes)
    string += ' | max reserved: {}'.format(
        get_max_memory_reserved() / mega_bytes)
    if get_parallel_state().get_dp_rank() == 0:
        print("[Rank {}] {}".format(torch.distributed.get_rank(), string),
            flush=True)
