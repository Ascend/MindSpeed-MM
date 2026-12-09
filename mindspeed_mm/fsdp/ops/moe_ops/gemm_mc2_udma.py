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

"""UDMA fused AllToAllV and grouped-matmul operators for MoE.

The MindSpeed-MM combine helper takes its send and receive counts in the
direction of the return transfer. Both DeepEP kernels instead take the original
dispatch tables: local tokens per global expert, then received tokens ordered
by source rank and local expert. The combine autograd wrapper swaps the two
arguments at that boundary.

The dispatcher collectively initializes the SHMEM group on its first forward.
The fused operators and their backward passes then reuse that group.
"""

import torch
import torch.distributed as dist
from torch.library import custom_op

from mindspeed_mm.fsdp.utils.device import IS_NPU_AVAILABLE


if IS_NPU_AVAILABLE:
    import torch_npu


_active_ep_group = None


def _get_ep_gmm_fused():
    try:
        import deep_ep_experimental.ep_gmm_fused as ep_gmm_fused
    except ModuleNotFoundError as exc:
        if exc.name not in ("deep_ep_experimental", "deep_ep_experimental.ep_gmm_fused"):
            raise
        raise ImportError(
            "UDMA EP-MC2 requires a DeepEP build providing deep_ep_experimental.ep_gmm_fused."
        ) from exc
    return ep_gmm_fused


def initialize_udma_group(group: dist.ProcessGroup) -> None:
    """Bootstrap DeepEP once, collectively on the dispatcher's EP group."""
    global _active_ep_group
    if group is None:
        raise ValueError("UDMA MC2 requires an expert-parallel process group.")
    if group is _active_ep_group:
        return
    if _active_ep_group is not None:
        raise RuntimeError("DeepEP UDMA already owns a different EP group in this process.")

    _get_ep_gmm_fused().init_udma_group(group=group)
    _active_ep_group = group


def destroy_udma_group() -> None:
    """Release the DeepEP runtime while its borrowed process group is alive."""
    global _active_ep_group
    if _active_ep_group is not None:
        _get_ep_gmm_fused().destroy_udma_group()
        _active_ep_group = None


def _validate_group(group: dist.ProcessGroup) -> tuple[int, int]:
    if group is None:
        raise ValueError("UDMA MC2 requires an expert-parallel process group.")

    ep_size = dist.get_world_size(group)
    ep_rank = dist.get_rank(group)
    if hasattr(dist, "get_process_group_ranks"):
        group_ranks = list(dist.get_process_group_ranks(group))
        global_rank = dist.get_rank()
        first_rank = global_rank // ep_size * ep_size
        expected_ranks = list(range(first_rank, first_rank + ep_size))
        if group_ranks != expected_ranks:
            raise ValueError(
                "UDMA MC2 currently requires each expert-parallel group to use "
                "contiguous, EP-size-aligned global ranks."
            )
    return ep_size, ep_rank


def _check_counts(
    send_counts: torch.Tensor,
    recv_counts: torch.Tensor,
    ep_size: int,
) -> int:
    expert_num = send_counts.numel()
    if recv_counts.numel() != expert_num:
        raise ValueError("send_counts and recv_counts must contain the same number of experts.")
    if expert_num % ep_size != 0:
        raise ValueError(
            f"Number of experts ({expert_num}) must be divisible by EP size ({ep_size})."
        )
    return expert_num


def _validate_udma_route_tensors(
    local_tokens: torch.Tensor,
    global_tokens: torch.Tensor,
    expert_num: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the one-dimensional route tensors used by UDMA wrappers."""
    if local_tokens.ndim != 1 or local_tokens.numel() != expert_num:
        raise ValueError(
            f"local_tokens must have shape ({expert_num},), got {tuple(local_tokens.shape)}."
        )
    if global_tokens.ndim != 1 or global_tokens.numel() != expert_num:
        raise ValueError(
            f"global_tokens must have shape ({expert_num},), "
            f"got {tuple(global_tokens.shape)}."
        )

    if local_tokens.dtype != global_tokens.dtype:
        raise ValueError("local_tokens and global_tokens must have the same dtype.")
    if local_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("local_tokens and global_tokens must use torch.int32 or torch.int64.")
    if local_tokens.device != global_tokens.device:
        raise ValueError("local_tokens and global_tokens must be on the same device.")
    return local_tokens.contiguous(), global_tokens.contiguous()


def _normalize_permute_output(
    permute_output: torch.Tensor,
    hidden_size: int,
    valid_tokens: int,
) -> torch.Tensor:
    """Validate permute_output's [valid_tokens, hidden_size] layout."""
    if permute_output.ndim != 2:
        raise RuntimeError(
            "UDMA permute_output must be two-dimensional, "
            f"got shape {tuple(permute_output.shape)}."
        )

    # UDMA may return a converted internal storage format, but its logical
    # PyTorch shape is [valid_tokens, hidden_size].
    if permute_output.shape[1] != hidden_size:
        raise RuntimeError(
            "UDMA permute_output must have logical shape "
            f"[{valid_tokens}, {hidden_size}], got {tuple(permute_output.shape)}."
        )
    if permute_output.shape[0] != valid_tokens:
        raise RuntimeError(
            f"UDMA permute_output has {permute_output.shape[0]} rows, "
            f"but routing metadata requires exactly {valid_tokens}."
        )
    return permute_output


@custom_op("mindspeed_mm::udma_all2allv_gmm", mutates_args=())
def udma_all2allv_gmm_op(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        local_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
        ep_size: int,
        expert_num: int,
        received_rows: int,
        output_all_to_allv: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    result = _get_ep_gmm_fused().alltoallv_gmm(
        inputs.contiguous(),
        weights,
        local_tokens,
        global_tokens,
        ep_size=ep_size,
        expert_num=expert_num,
        received_rows=received_rows,
        output_all_to_allv=output_all_to_allv,
    )
    if output_all_to_allv:
        return result
    return result, inputs.new_empty((0, inputs.shape[-1]))


def _all2all_grouped_matmul(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    local_tokens: torch.Tensor,
    global_tokens: torch.Tensor,
    ep_size: int,
    expert_num: int,
    valid_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    local_tokens, global_tokens = _validate_udma_route_tensors(
        local_tokens,
        global_tokens,
        expert_num,
    )
    # Transposed weights used by the inverse direction in backward are views.
    # The UDMA extension requires a physically contiguous weight tensor.
    weights = weights.contiguous()
    if valid_rows is None:
        valid_rows = int(global_tokens.sum().item())
    output, permute_output = udma_all2allv_gmm_op(
        inputs,
        weights,
        local_tokens,
        global_tokens,
        ep_size=ep_size,
        expert_num=expert_num,
        received_rows=valid_rows,
        output_all_to_allv=True,
    )

    if output.shape[0] != valid_rows:
        raise RuntimeError(
            f"UDMA AllToAllV+GMM returned {output.shape[0]} rows, but routing metadata "
            f"requires exactly {valid_rows}."
        )
    permute_output = _normalize_permute_output(
        permute_output,
        hidden_size=inputs.shape[-1],
        valid_tokens=valid_rows,
    )
    return output, permute_output


@custom_op("mindspeed_mm::udma_gmm_all2allv", mutates_args=())
def udma_gmm_all2allv_op(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        local_tokens: torch.Tensor,
        global_tokens: torch.Tensor,
        ep_size: int,
        expert_num: int,
        output_rows: int,
) -> torch.Tensor:
    out = inputs.new_empty((output_rows, weights.shape[-1]))
    return _get_ep_gmm_fused().gmm_alltoallv(
        inputs.contiguous(),
        weights,
        local_tokens,
        global_tokens,
        ep_size=ep_size,
        expert_num=expert_num,
        out=out,
    )


def _grouped_matmul_all2all(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    local_tokens: torch.Tensor,
    global_tokens: torch.Tensor,
    ep_size: int,
    expert_num: int,
    output_rows: int | None = None,
) -> torch.Tensor:
    local_tokens, global_tokens = _validate_udma_route_tensors(
        local_tokens,
        global_tokens,
        expert_num,
    )
    # Enforce the extension contract at the boundary for both public forward
    # calls and inverse-direction calls from autograd backward.
    weights = weights.contiguous()
    if output_rows is None:
        output_rows = int(local_tokens.sum().item())
    output = udma_gmm_all2allv_op(
        inputs,
        weights,
        local_tokens,
        global_tokens,
        ep_size=ep_size,
        expert_num=expert_num,
        output_rows=output_rows,
    )
    return output


def _grouped_weight_grad(
    inputs: torch.Tensor,
    output_grad: torch.Tensor,
    group_list: torch.Tensor,
) -> torch.Tensor:
    return torch_npu.npu_grouped_matmul(
        [inputs.T],
        [output_grad],
        bias=None,
        group_list=group_list,
        split_item=3,
        group_type=2,
        group_list_type=1,
    )[0]


class AllToAllGroupedMatmul(torch.autograd.Function):
    """Autograd wrapper for UDMA AllToAllV + grouped matmul."""

    @staticmethod
    def forward(ctx, inputs, weights, group, send_counts, recv_counts, shared_inputs, shared_weight, received_rows=None):
        if shared_inputs is not None or shared_weight is not None:
            raise NotImplementedError("UDMA MC2 does not support fused shared experts.")

        ep_size, _ = _validate_group(group)
        expert_num = _check_counts(send_counts, recv_counts, ep_size)
        output, permute_output = _all2all_grouped_matmul(
            inputs,
            weights,
            send_counts,
            recv_counts,
            ep_size,
            expert_num,
            valid_rows=received_rows,
        )

        ctx.save_for_backward(weights, send_counts, recv_counts, permute_output)
        ctx.ep_size = ep_size
        ctx.expert_num = expert_num
        # The inverse communication returns one gradient row per input row.
        ctx.input_rows = inputs.shape[0]
        return output, None

    @staticmethod
    def backward(ctx, output_grad, shared_output_grad):
        weights, send_counts, recv_counts, permute_output = ctx.saved_tensors
        inputs_grad = _grouped_matmul_all2all(
            output_grad,
            weights.transpose(-1, -2),
            send_counts,
            recv_counts,
            ctx.ep_size,
            ctx.expert_num,
            output_rows=ctx.input_rows,
        )

        group_list = recv_counts.reshape(ctx.ep_size, -1).sum(dim=0)
        weights_grad = _grouped_weight_grad(permute_output, output_grad, group_list)
        grads = (inputs_grad, weights_grad, None, None, None, None, None)
        return grads + (None,) if len(ctx.needs_input_grad) == 8 else grads


class GroupedMatmulAllToAll(torch.autograd.Function):
    """Autograd wrapper for UDMA grouped matmul + AllToAllV."""

    @staticmethod
    def forward(ctx, inputs, weights, group, send_counts, recv_counts, shared_inputs, shared_weight, output_rows=None):
        if shared_inputs is not None or shared_weight is not None:
            raise NotImplementedError("UDMA MC2 does not support fused shared experts.")

        ep_size, _ = _validate_group(group)
        expert_num = _check_counts(send_counts, recv_counts, ep_size)
        output = _grouped_matmul_all2all(
            inputs,
            weights,
            recv_counts,
            send_counts,
            ep_size,
            expert_num,
            output_rows=output_rows,
        )

        ctx.save_for_backward(inputs, weights, send_counts, recv_counts)
        ctx.ep_size = ep_size
        ctx.expert_num = expert_num
        # The inverse communication returns one gradient row per input row.
        ctx.input_rows = inputs.shape[0]
        return output, None

    @staticmethod
    def backward(ctx, output_grad, shared_output_grad):
        inputs, weights, send_counts, recv_counts = ctx.saved_tensors
        inputs_grad, permute_grad = _all2all_grouped_matmul(
            output_grad,
            weights.transpose(-1, -2),
            recv_counts,
            send_counts,
            ctx.ep_size,
            ctx.expert_num,
            valid_rows=ctx.input_rows,
        )

        group_list = send_counts.reshape(ctx.ep_size, -1).sum(dim=0)
        weights_grad = _grouped_weight_grad(inputs, permute_grad, group_list)
        grads = (inputs_grad, weights_grad, None, None, None, None, None)
        return grads + (None,) if len(ctx.needs_input_grad) == 8 else grads


def all2all_grouped_matmul(
    inputs,
    weights,
    group,
    send_counts,
    recv_counts,
    shared_inputs=None,
    shared_weight=None,
    received_rows=None,
):
    output = AllToAllGroupedMatmul.apply(
        inputs,
        weights,
        group,
        send_counts,
        recv_counts,
        shared_inputs,
        shared_weight,
        received_rows,
    )
    if shared_inputs is not None:
        return output[0], output[1]
    return output[0]


def grouped_matmul_all2all(
    inputs,
    weights,
    group,
    send_counts,
    recv_counts,
    shared_inputs=None,
    shared_weight=None,
    output_rows=None,
):
    output = GroupedMatmulAllToAll.apply(
        inputs,
        weights,
        group,
        send_counts,
        recv_counts,
        shared_inputs,
        shared_weight,
        output_rows,
    )
    if shared_inputs is not None:
        return output[0], output[1]
    return output[0]
