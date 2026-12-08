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

"""Chunked per-tensor norm helper for backends that materialize fp32 copies.

``torch._foreach_norm(tensors, p, dtype=torch.float32)`` is documented to compute
in the requested dtype. On torch_npu it instead materializes fp32 copies of all
tensors in the group up front, so the peak grows with the group's total size
(issue #859). ``foreach_norm_by_chunk`` keeps the same "one fp32 p-norm per
tensor, in input order" contract while bounding the temporary fp32 copy of a
single tensor to ``chunk_elems`` elements. Non-NPU backends keep the original
foreach kernel, so their behavior and performance are unchanged.
"""

import math
from typing import List

import torch
from torch.utils._foreach_utils import _device_has_foreach_support, _has_foreach_support

# 32M elements = 128 MB of fp32 temporary copy per chunk.
_DEFAULT_CHUNK_ELEMS = 32 * 1024 * 1024


def _iter_chunks(tensor: torch.Tensor, chunk_elems: int):
    """Yield views of ``tensor`` holding at most ``chunk_elems`` elements each.

    Contiguous tensors are sliced as a flat view. Non-contiguous tensors are
    sliced along dim 0 (a view, no copy); if a single dim-0 slice is still larger
    than a chunk, descend into it and slice the next dimension, until each grain
    fits. Non-contiguous tensors therefore never require a full-tensor copy.
    """
    numel = tensor.numel()
    if numel <= chunk_elems:
        yield tensor
        return
    if tensor.is_contiguous():
        flat = tensor.reshape(-1)  # view for contiguous tensors
        for start in range(0, numel, chunk_elems):
            yield flat[start:start + chunk_elems]
        return
    if tensor.dim() >= 2:
        row_elems = max(1, numel // tensor.shape[0])
        if row_elems > chunk_elems:
            for index in range(tensor.shape[0]):
                yield from _iter_chunks(tensor[index], chunk_elems)
            return
        slice_rows = max(1, chunk_elems // row_elems)
        for start in range(0, tensor.shape[0], slice_rows):
            yield tensor[start:start + slice_rows]
        return
    # 1-D non-contiguous view: slice dim 0, each slice stays a view.
    for start in range(0, numel, chunk_elems):
        yield tensor[start:start + chunk_elems]


def _chunked_tensor_norm(tensor: torch.Tensor, p: float, chunk_elems: int, dtype: torch.dtype) -> torch.Tensor:
    """``torch.norm(tensor.to(dtype), p)`` with a bounded fp32 temporary.

    The p-norm is additive over a partition of the tensor's elements, so
    accumulating ``||chunk||_p ** p`` and taking the p-th root once at the end
    yields the same value up to floating-point rounding.
    """
    if tensor.numel() == 0:
        return torch.zeros((), device=tensor.device, dtype=torch.float32)
    acc = torch.zeros((), device=tensor.device, dtype=torch.float32)
    for grain in _iter_chunks(tensor, chunk_elems):
        acc = acc + torch.norm(grain.to(dtype), p=p) ** p
    return acc ** (1.0 / p)


def foreach_norm_by_chunk(
    tensors: List[torch.Tensor],
    p: float,
    *,
    dtype: torch.dtype = torch.float32,
    chunk_elems: int = _DEFAULT_CHUNK_ELEMS,
) -> List[torch.Tensor]:
    """Drop-in replacement for ``torch._foreach_norm(tensors, p, dtype=dtype)``.

    Returns one 0-dim fp32 p-norm per input tensor, in input order. On NPU,
    non-``dtype`` groups are computed chunk by chunk so the temporary fp32 copy
    never exceeds ``chunk_elems`` elements per tensor; fp32 groups and non-NPU
    backends take the original foreach kernel unchanged.

    ``p`` must be finite and positive (the infinite norm is handled separately
    by the caller through ``_local_max``).
    """
    if not math.isfinite(p) or p <= 0:
        raise ValueError(f"foreach_norm_by_chunk expects a finite positive p, got {p}")
    if chunk_elems <= 0:
        raise ValueError(f"foreach_norm_by_chunk expects a positive chunk_elems, got {chunk_elems}")
    if not tensors:
        return []

    device = tensors[0].device
    if device.type != "npu":
        supported = _has_foreach_support(tensors, device) or _device_has_foreach_support(device)
        if all(tensor.dtype == dtype for tensor in tensors):
            if supported:
                return torch._foreach_norm(tensors, p)
            return [torch.norm(tensor, p=p) for tensor in tensors]
        if supported:
            return torch._foreach_norm(tensors, p, dtype=dtype)
        return [torch.norm(tensor.to(dtype), p=p) for tensor in tensors]

    # NPU: a dtype cast is what materializes the copies, so only cast-bearing
    # groups are chunked; an all-fp32 group keeps the exact baseline kernel.
    if all(tensor.dtype == dtype for tensor in tensors):
        supported = _has_foreach_support(tensors, device) or _device_has_foreach_support(device)
        if supported:
            return torch._foreach_norm(tensors, p)
        return [torch.norm(tensor, p=p) for tensor in tensors]
    return [_chunked_tensor_norm(tensor, p, chunk_elems, dtype) for tensor in tensors]
