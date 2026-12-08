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

"""Ascend 950 gated RMSNorm specialization with FP32 intermediates.

Keep the shared default kernel and autograd interface unchanged. Only the
explicit GLM Ascend 950 option imports this module. The fused kernels and
launch policy retain the validated Ascend 950 implementation.
"""
from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from mindspeed_mm.fsdp.utils.device import get_vector_num, is_arch35
from mindspeed_mm.fsdp.ops.rmsnorm_gated.rmsnorm_gated_triton import (
    _MAX_FORWARD_TILE_ELEMENTS,
    _MAX_BACKWARD_TILE_ELEMENTS,
    _PREFETCH_ROW_THRESHOLD,
    _supported_inputs,
    _program_count,
    _tile_rows,
    _rmsnorm_gated_reduce_dweight_kernel,
)

@triton.jit(do_not_specialize=["num_rows"])
def _rmsnorm_gated_forward_kernel(
    y_ptr,
    rstd_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    num_rows,
    eps: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    IS_SILU: tl.constexpr,
    FP32_INTERMEDIATES: tl.constexpr,
    CAST_WEIGHTED_NORM: tl.constexpr,
    CONTIGUOUS_PARTITION: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    PREFETCH_LOADS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    if EVEN_N:
        weight = tl.load(weight_ptr + cols).to(tl.float32)
    else:
        weight = tl.load(
            weight_ptr + cols,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)

    if CONTIGUOUS_PARTITION:
        num_row_blocks = (num_rows + BLOCK_M - 1) // BLOCK_M
        blocks_per_program = (
            num_row_blocks + num_programs - 1
        ) // num_programs
        rows_per_program = blocks_per_program * BLOCK_M
        row_start = pid * rows_per_program
        row_end = tl.minimum(row_start + rows_per_program, num_rows)
        row_step = BLOCK_M
    else:
        row_start = pid * BLOCK_M
        row_end = num_rows
        row_step = num_programs * BLOCK_M

    for row0 in range(row_start, row_end, row_step):
        rows = row0 + tl.arange(0, BLOCK_M)
        row_mask = rows < num_rows
        if EVEN_N:
            mask = row_mask[:, None]
        else:
            mask = row_mask[:, None] & col_mask[None, :]
        offsets = rows[:, None] * N + cols[None, :]

        if PREFETCH_LOADS:
            x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            gate_raw = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
            gate = gate_raw.to(tl.float32)
        else:
            x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            gate = tl.load(
                gate_ptr + offsets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        x = x_raw.to(tl.float32)
        variance = tl.sum(x * x, axis=1) / N
        rstd = 1.0 / tl.sqrt(variance + eps)

        normalized = x * rstd[:, None]
        if not FP32_INTERMEDIATES:
            normalized = normalized.to(x_raw.dtype).to(tl.float32)
        transformed = normalized * weight[None, :]
        if CAST_WEIGHTED_NORM:
            transformed = transformed.to(x_raw.dtype).to(tl.float32)

        sigmoid_gate = tl.sigmoid(gate)
        if IS_SILU:
            transformed *= gate * sigmoid_gate
        else:
            transformed *= sigmoid_gate

        tl.store(y_ptr + offsets, transformed, mask=mask)
        if STORE_RSTD:
            tl.store(rstd_ptr + rows, rstd, mask=row_mask)



@triton.jit(do_not_specialize=["num_rows"])
def _rmsnorm_gated_backward_kernel(
    dx_ptr,
    dgate_ptr,
    partial_dweight_ptr,
    dy_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    num_rows,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    IS_SILU: tl.constexpr,
    FP32_INTERMEDIATES: tl.constexpr,
    CAST_WEIGHTED_NORM: tl.constexpr,
    COMPUTE_DWEIGHT: tl.constexpr,
    CONTIGUOUS_PARTITION: tl.constexpr,
    PREFETCH_LOADS: tl.constexpr,
    SCHEDULE_EARLY: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    if EVEN_N:
        weight = tl.load(weight_ptr + cols).to(tl.float32)
    else:
        weight = tl.load(
            weight_ptr + cols,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)
    dweight = tl.zeros((BLOCK_N,), dtype=tl.float32)

    if CONTIGUOUS_PARTITION:
        num_row_blocks = (num_rows + BLOCK_M - 1) // BLOCK_M
        blocks_per_program = (
            num_row_blocks + num_programs - 1
        ) // num_programs
        rows_per_program = blocks_per_program * BLOCK_M
        row_start = pid * rows_per_program
        row_end = tl.minimum(row_start + rows_per_program, num_rows)
        row_step = BLOCK_M
    else:
        row_start = pid * BLOCK_M
        row_end = num_rows
        row_step = num_programs * BLOCK_M

    for row0 in range(row_start, row_end, row_step):
        rows = row0 + tl.arange(0, BLOCK_M)
        row_mask = rows < num_rows
        if EVEN_N:
            mask = row_mask[:, None]
        else:
            mask = row_mask[:, None] & col_mask[None, :]
        offsets = rows[:, None] * N + cols[None, :]

        if PREFETCH_LOADS:
            x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            gate_raw = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
            dy_raw = tl.load(dy_ptr + offsets, mask=mask, other=0.0)
            rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
            x = x_raw.to(tl.float32)
            gate = gate_raw.to(tl.float32)
            dy = dy_raw.to(tl.float32)
        else:
            x_raw = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            gate = tl.load(
                gate_ptr + offsets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            dy = tl.load(
                dy_ptr + offsets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
            x = x_raw.to(tl.float32)
        normalized = x * rstd[:, None]
        if not FP32_INTERMEDIATES:
            normalized = normalized.to(x_raw.dtype).to(tl.float32)
        transformed = normalized * weight[None, :]
        if CAST_WEIGHTED_NORM:
            transformed = transformed.to(x_raw.dtype).to(tl.float32)

        sigmoid_gate = tl.sigmoid(gate)
        if IS_SILU:
            activated_gate = gate * sigmoid_gate
            grad_activation = sigmoid_gate * (
                1.0 + gate * (1.0 - sigmoid_gate)
            )
        else:
            activated_gate = sigmoid_gate
            grad_activation = sigmoid_gate * (1.0 - sigmoid_gate)

        d_transformed = dy * activated_gate
        if CAST_WEIGHTED_NORM:
            d_transformed = d_transformed.to(x_raw.dtype).to(tl.float32)
        if SCHEDULE_EARLY:
            # Finish these consumers before the RMS reduction so fewer large
            # intermediates stay live across it on Ascend 950DT.
            if COMPUTE_DWEIGHT:
                dweight += tl.sum(d_transformed * normalized, axis=0)
            dgate = (dy * transformed) * grad_activation
            tl.store(dgate_ptr + offsets, dgate, mask=mask)
        else:
            d_activated_gate = dy * transformed

        d_normalized = d_transformed * weight[None, :]
        if not FP32_INTERMEDIATES:
            # Differentiate the default cast of the normalized activations.
            d_normalized = d_normalized.to(x_raw.dtype).to(tl.float32)
        dot = tl.sum(d_normalized * x, axis=1)
        rstd3_over_n = rstd * rstd * rstd / N
        dx = rstd[:, None] * d_normalized - (
            x * dot[:, None] * rstd3_over_n[:, None]
        )
        tl.store(dx_ptr + offsets, dx, mask=mask)
        if not SCHEDULE_EARLY:
            dgate = d_activated_gate * grad_activation
            tl.store(dgate_ptr + offsets, dgate, mask=mask)
            if COMPUTE_DWEIGHT:
                dweight += tl.sum(d_transformed * normalized, axis=0)

    if COMPUTE_DWEIGHT:
        tl.store(
            partial_dweight_ptr + pid * N + cols,
            dweight,
            mask=col_mask,
        )



def _launch_forward(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    activation: str,
    block_rows: int,
    program_limit: int,
    contiguous_partition: bool,
    save_rstd: bool,
    fp32_intermediates: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    x = hidden_states.contiguous()
    g = gate.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    dim = x.shape[-1]
    num_rows = x.numel() // dim
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_n = triton.next_power_of_2(dim)
    effective_rows = _tile_rows(
        block_rows,
        block_n,
        _MAX_FORWARD_TILE_ELEMENTS,
    )
    rstd = torch.empty(
        num_rows if save_rstd else 1,
        dtype=torch.float32,
        device=x.device,
    )
    grid = (_program_count(num_rows, effective_rows, program_limit),)
    prefetch_loads = num_rows >= _PREFETCH_ROW_THRESHOLD
    _rmsnorm_gated_forward_kernel[grid](
        y,
        rstd,
        x,
        g,
        w,
        num_rows,
        eps,
        N=dim,
        BLOCK_N=block_n,
        BLOCK_M=effective_rows,
        EVEN_N=block_n == dim,
        IS_SILU=activation == "silu",
        FP32_INTERMEDIATES=fp32_intermediates,
        CAST_WEIGHTED_NORM=(
            not fp32_intermediates and torch.promote_types(x.dtype, w.dtype) != torch.float32
        ),
        CONTIGUOUS_PARTITION=contiguous_partition,
        STORE_RSTD=save_rstd,
        PREFETCH_LOADS=prefetch_loads,
    )
    return y, (rstd if save_rstd else None)



def _rmsnorm_gated_forward(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "silu",
    *,
    block_rows: int = 32,
    program_limit: int = 40,
    contiguous_partition: bool = True,
    fp32_intermediates: bool = False,
) -> torch.Tensor:
    """Run the fused forward without building an autograd graph."""
    y, _ = _launch_forward(
        hidden_states,
        gate,
        weight,
        eps,
        activation,
        block_rows,
        program_limit,
        contiguous_partition,
        save_rstd=False,
        fp32_intermediates=fp32_intermediates,
    )
    return y



class RMSNormGatedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        activation: str,
        block_rows: int,
        program_limit: int,
        backward_block_rows: int,
        contiguous_partition: bool,
        fp32_intermediates: bool,
    ):
        x = hidden_states.contiguous()
        g = gate.contiguous()
        w = weight if weight.is_contiguous() else weight.contiguous()
        y, rstd = _launch_forward(
            x,
            g,
            w,
            eps,
            activation,
            block_rows,
            program_limit,
            contiguous_partition,
            save_rstd=True,
            fp32_intermediates=fp32_intermediates,
        )
        ctx.save_for_backward(x, g, w, rstd)
        ctx.activation = activation
        ctx.program_limit = program_limit
        ctx.backward_block_rows = backward_block_rows
        ctx.contiguous_partition = contiguous_partition
        ctx.fp32_intermediates = fp32_intermediates
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, gate, weight, rstd = ctx.saved_tensors
        dy = grad_output.contiguous()
        dim = x.shape[-1]
        num_rows = x.numel() // dim
        if num_rows == 0:
            return (
                torch.empty_like(x) if ctx.needs_input_grad[0] else None,
                torch.empty_like(gate) if ctx.needs_input_grad[1] else None,
                (
                    torch.zeros_like(weight)
                    if ctx.needs_input_grad[2]
                    else None
                ),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        block_n = triton.next_power_of_2(dim)
        effective_rows = _tile_rows(
            ctx.backward_block_rows,
            block_n,
            _MAX_BACKWARD_TILE_ELEMENTS,
        )
        num_programs = _program_count(
            num_rows,
            effective_rows,
            ctx.program_limit,
        )
        prefetch_loads = num_rows >= _PREFETCH_ROW_THRESHOLD

        dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        dgate = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
        compute_dweight = ctx.needs_input_grad[2]
        if compute_dweight:
            partial_dweight = torch.empty(
                (num_programs, dim),
                dtype=torch.float32,
                device=weight.device,
            )
            dweight = torch.empty_like(weight)
        else:
            partial_dweight = torch.empty(
                1,
                dtype=torch.float32,
                device=weight.device,
            )
            dweight = None

        _rmsnorm_gated_backward_kernel[(num_programs,)](
            dx,
            dgate,
            partial_dweight,
            dy,
            x,
            gate,
            weight,
            rstd,
            num_rows,
            N=dim,
            BLOCK_N=block_n,
            BLOCK_M=effective_rows,
            EVEN_N=block_n == dim,
            IS_SILU=ctx.activation == "silu",
            FP32_INTERMEDIATES=ctx.fp32_intermediates,
            CAST_WEIGHTED_NORM=(
                not ctx.fp32_intermediates and torch.promote_types(x.dtype, weight.dtype) != torch.float32
            ),
            COMPUTE_DWEIGHT=compute_dweight,
            CONTIGUOUS_PARTITION=ctx.contiguous_partition,
            PREFETCH_LOADS=prefetch_loads,
            SCHEDULE_EARLY=is_arch35(),
        )
        if compute_dweight:
            _rmsnorm_gated_reduce_dweight_kernel[(1,)](
                partial_dweight,
                dweight,
                num_programs,
                N=dim,
                BLOCK_N=block_n,
            )

        return (
            dx if ctx.needs_input_grad[0] else None,
            dgate if ctx.needs_input_grad[1] else None,
            dweight,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )



def rmsnorm_gated(hidden_states, gate, weight, eps=1e-6, activation="silu", *,
                  block_rows=None, backward_block_rows=None, program_limit=None,
                  contiguous_partition=True):
    """Run the opt-in Ascend 950 FP32-intermediate specialization."""
    if not is_arch35():
        raise ValueError("FP32 gated RMSNorm requires Ascend 950PR&950DT series products")
    fp32_intermediates = True
    if not _supported_inputs(hidden_states, gate, weight):
        raise ValueError("Triton gated RMSNorm does not support these inputs")
    if activation not in {"silu", "sigmoid"}:
        raise ValueError("activation must be 'silu' or 'sigmoid'")
    if any(value is not None and value <= 0
           for value in (block_rows, backward_block_rows, program_limit)):
        raise ValueError("block sizes and program_limit must be positive")
    # Device detection is needed only to select a default launch parameter.
    tuned = True if (
        block_rows is None or program_limit is None
    ) else False
    if program_limit is None:
        program_limit = get_vector_num(hidden_states.device) if tuned else 40
    # Balance the available programs against the number of input rows.
    # The kernel applies its element-capacity limit based on the hidden width.
    if block_rows is None:
        num_rows = hidden_states.numel() // hidden_states.shape[-1]
        rows_per_program = max(1, triton.cdiv(num_rows, program_limit))
        block_rows = min(64, triton.next_power_of_2(rows_per_program)) if tuned else 32
    backward_block_rows = 32 if backward_block_rows is None else backward_block_rows
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or gate.requires_grad or weight.requires_grad
    )
    if needs_grad:
        return RMSNormGatedFunction.apply(
            hidden_states, gate, weight, eps, activation, block_rows,
            program_limit, backward_block_rows, contiguous_partition, fp32_intermediates,
        )
    return _rmsnorm_gated_forward(
        hidden_states, gate, weight, eps, activation,
        block_rows=block_rows, program_limit=program_limit,
        contiguous_partition=contiguous_partition, fp32_intermediates=fp32_intermediates,
    )



__all__ = ["rmsnorm_gated"]
