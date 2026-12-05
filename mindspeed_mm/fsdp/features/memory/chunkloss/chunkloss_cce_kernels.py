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

"""Triton kernels for CCE vocab-tile streaming loss.

This module owns everything that depends on Triton: the two tile kernels and the
fused autograd Function. It is imported lazily from chunkloss_cce_fused.py so that
the rest of the codebase (including loss_func.py) can run in environments without
Triton installed as long as CCE loss is not enabled.

Ported from a colleague's cce_npu_ms.py + cce_npu_fused.py.
Algorithm origin: Apple Cut-Cross-Entropy (ml-cross-entropy), adapted for NPU.

Key ideas:
  1. Forward: stream logits tile-by-tile along the vocab dimension, merge logsumexp online,
     extract the correct-class logit directly. By default only lse (N,) is saved for backward;
     store_logits=True also saves the full (N, V) logits in the hidden dtype.
  2. Backward: recompute logits tiles from saved lse or load the stored tiles, compute
     p = softmax - onehot, and accumulate dE/dC at tile granularity without materializing full p.
  3. Dual-stream: the current stream runs matmuls, a dedicated vector stream runs tile kernels,
     NSLOT=3 tile buffers rotate, events enforce ordering.

Replaces the three-layer stack (ChunkLoss + calculate_lm_loss + fixed_cross_entropy) in chunkloss.py.
"""
import torch
import triton
import triton.language as tl

from mindspeed_mm.fsdp.utils.device import create_event, create_stream, get_current_stream, switch_to_specified_stream


# Number of rotating tile buffer slots. K=2~3 is enough.
# Slot cost: CCE slices along vocab dimension -> slot size = (N, vt),
# decoupled from large V. 3 slots ~1.5 GiB @V=248k.
NSLOT = 3

# Stream creation on Ascend is expensive (can introduce hundreds of ms bubbles per call).
# Cache the vector stream globally; events are lightweight and created on demand.
_VECTOR_STREAMS = {}


def _get_vector_stream(device):
    key = device.index if device.index is not None else -1
    if key not in _VECTOR_STREAMS:
        _VECTOR_STREAMS[key] = create_stream(device)
    return _VECTOR_STREAMS[key]


def _tile_ranges(V, vt):
    return [(v0, min(v0 + vt, V)) for v0 in range(0, V, vt)]


@triton.jit
def _fwd_tile_kernel(
    TILE, Y, M, S, COR,
    N, vt, V0,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Forward tile kernel: single-pass online softmax + correct-class logit extraction.

    Each program handles a (BR, BV) 2D block. The one-row-per-program version
    achieves only ~100 GB/s (scalar overhead + small vectors); the 2D version
    measures ~370 GB/s.
    """
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < N
    m_in = tl.load(M + rows, mask=rmask, other=-float('inf'))
    s_in = tl.load(S + rows, mask=rmask, other=0.0)
    y = tl.load(Y + rows, mask=rmask, other=IGNORE_INDEX).to(tl.int32)

    mt = tl.full((BR,), -float('inf'), tl.float32)
    st = tl.zeros((BR,), tl.float32)
    cor = tl.zeros((BR,), tl.float32)
    y_loc = y - V0
    # Single-pass online softmax + correct-class logit extraction
    for v0 in range(0, vt, BV):
        offs = v0 + tl.arange(0, BV)
        x = tl.load(
            TILE + rows[:, None] * stride_tn + offs[None, :],
            mask=rmask[:, None] & (offs < vt)[None, :], other=-float('inf'),
        ).to(tl.float32)
        nm = tl.maximum(mt, tl.max(x, axis=1))
        st = st * tl.exp(mt - nm) + tl.sum(tl.exp(x - nm[:, None]), axis=1)
        mt = nm
        cor += tl.sum(tl.where(offs[None, :] == y_loc[:, None], x, 0.0), axis=1)

    # Merge (m, s) across tiles
    new_m = tl.maximum(m_in, mt)
    s_new = s_in * tl.exp(m_in - new_m) + st * tl.exp(mt - new_m)
    tl.store(M + rows, new_m, mask=rmask)
    tl.store(S + rows, s_new, mask=rmask)
    valid = (y != IGNORE_INDEX) & (y_loc >= 0) & (y_loc < vt)
    tl.store(COR + rows,
             tl.load(COR + rows, mask=rmask, other=0.0) + tl.where(valid, cor, 0.0),
             mask=rmask)


@triton.jit
def _fwd_tile_store_kernel(
    TILE, G, Y, M, S, COR,
    N, vt, V0,
    stride_tn, stride_gn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Forward online softmax with a bf16 copy of each tile saved for backward."""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    m_in = tl.load(M + rows, mask=rmask, other=-float('inf'))
    s_in = tl.load(S + rows, mask=rmask, other=0.0)
    y = tl.load(Y + rows, mask=rmask, other=IGNORE_INDEX).to(tl.int32)

    mt = tl.full((BR,), -float('inf'), tl.float32)
    st = tl.zeros((BR,), tl.float32)
    cor = tl.zeros((BR,), tl.float32)
    y_loc = y - V0
    for v0 in range(0, vt, BV):
        offs = v0 + tl.arange(0, BV)
        lm = rmask[:, None] & (offs < vt)[None, :]
        x = tl.load(TILE + rows[:, None] * stride_tn + offs[None, :],
                    mask=lm, other=-float('inf')).to(tl.float32)
        tl.store(G + rows64[:, None] * stride_gn + (V0 + offs)[None, :],
                 x.to(G.dtype.element_ty), mask=lm)
        nm = tl.maximum(mt, tl.max(x, axis=1))
        st = st * tl.exp(mt - nm) + tl.sum(tl.exp(x - nm[:, None]), axis=1)
        mt = nm
        cor += tl.sum(tl.where(offs[None, :] == y_loc[:, None], x, 0.0), axis=1)

    new_m = tl.maximum(m_in, mt)
    s_new = s_in * tl.exp(m_in - new_m) + st * tl.exp(mt - new_m)
    tl.store(M + rows, new_m, mask=rmask)
    tl.store(S + rows, s_new, mask=rmask)
    valid = (y != IGNORE_INDEX) & (y_loc >= 0) & (y_loc < vt)
    tl.store(COR + rows,
             tl.load(COR + rows, mask=rmask, other=0.0) + tl.where(valid, cor, 0.0),
             mask=rmask)


@triton.jit
def _bwd_tile_load_kernel(
    G, TILE, Y, LSE,
    N, vt, V0,
    stride_gn, stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Load a saved tile and write p=softmax-onehot into a contiguous slot."""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    y = tl.load(Y + rows, mask=rmask, other=IGNORE_INDEX).to(tl.int32)
    lse = tl.load(LSE + rows, mask=rmask, other=0.0)
    y_loc = y - V0
    valid = (y != IGNORE_INDEX) & rmask

    for v0 in range(0, vt, BV):
        offs = v0 + tl.arange(0, BV)
        lm = rmask[:, None] & (offs < vt)[None, :]
        x = tl.load(G + rows64[:, None] * stride_gn + (V0 + offs)[None, :],
                    mask=lm, other=-float('inf')).to(tl.float32)
        p = tl.exp(x - lse[:, None])
        p = tl.where(offs[None, :] == y_loc[:, None], p - 1.0, p)
        p = tl.where(valid[:, None], p, 0.0)
        tl.store(TILE + rows[:, None] * stride_tn + offs[None, :],
                 p.to(TILE.dtype.element_ty), mask=lm)


@triton.jit
def _bwd_tile_kernel(
    TILE, Y, LSE,
    N, vt, V0,
    stride_tn,
    IGNORE_INDEX: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
):
    """Backward tile kernel: single-pass p=softmax-onehot, write back in-place (bf16).

    Note: on triton-ascend, (vector bool) & (scalar bool) triggers a vector core
    exception. Use 2D where or split where expressions (the valid[:, None] pattern below).
    In-place kernels cannot use triton.autotune -- autotune runs the kernel multiple times,
    and subsequent reads will see already-overwritten gradients.
    """
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < N
    y = tl.load(Y + rows, mask=rmask, other=IGNORE_INDEX).to(tl.int32)
    lse = tl.load(LSE + rows, mask=rmask, other=0.0)
    y_loc = y - V0
    valid = (y != IGNORE_INDEX) & rmask

    for v0 in range(0, vt, BV):
        offs = v0 + tl.arange(0, BV)
        lm = rmask[:, None] & (offs < vt)[None, :]
        x = tl.load(TILE + rows[:, None] * stride_tn + offs[None, :],
                    mask=lm, other=-float('inf')).to(tl.float32)
        p = tl.exp(x - lse[:, None])
        p = tl.where(offs[None, :] == y_loc[:, None], p - 1.0, p)
        p = tl.where(valid[:, None], p, 0.0)
        tl.store(TILE + rows[:, None] * stride_tn + offs[None, :],
                 p.to(TILE.dtype.element_ty), mask=lm)


class ChunkLossCceFused(torch.autograd.Function):
    """CCE vocab-tile streaming + 2D tile fused kernel + dual-stream pipelining.

    Replaces ChunkLoss + calculate_lm_loss + fixed_cross_entropy in chunkloss.py.
    Corresponds to a colleague's cce_npu_ms implementation.

    Args:
        hidden_states: (N, H) bf16, already flattened
        head_weight: (V, H) bf16
        shift_labels: (N,) int64, already flattened
        vt: vocab tile size, recommended 4096
        ignore_index: default -100
        store_logits: save full logits in the hidden dtype and skip backward recompute when True

    Dual-stream pipeline:
      - current stream: all matmuls (fwd projection / bwd recompute / dC / dE-addmm)
      - vector stream: sequential tile kernels (online softmax state is ordered; grad_e addmm is
        naturally ordered within the current stream)
      - NSLOT=3 tile buffers rotate, events enforce ordering:
        wait kernel(i-NSLOT) before writing slot, wait matmul(i) before kernel(i),
        wait kernel(i) before dC/dE(i)
      - Prefetch: each iteration enqueues the next tile's matmul before the current tile's gradient matmul
    """

    @staticmethod
    def forward(ctx, hidden_states, head_weight, shift_labels, vt, ignore_index=-100, store_logits=False):
        hidden = hidden_states.contiguous()
        weight = head_weight.contiguous()
        labels = shift_labels.contiguous()
        N, D = hidden.shape
        V = weight.shape[0]
        device = hidden.device

        m = torch.full((N,), -float('inf'), dtype=torch.float32, device=device)
        s = torch.zeros(N, dtype=torch.float32, device=device)
        correct = torch.zeros(N, dtype=torch.float32, device=device)
        logits_buf = torch.empty(N, V, dtype=hidden.dtype, device=device) if store_logits else None

        tiles = _tile_ranges(V, vt)
        T = len(tiles)
        cur = get_current_stream()
        s_vec = _get_vector_stream(device)

        slots = [torch.empty(N, vt, dtype=hidden.dtype, device=device) for _ in range(NSLOT)]
        ev_mm = [create_event() for _ in range(T)]
        ev_k = [create_event() for _ in range(T)]

        # Critical: the two loops must be interleaved on the host side.
        # wait_event before record is a no-op. If the cube loop finishes first,
        # then the vec loop runs, all slot-reuse waits become no-ops, and matmul
        # will overwrite slots still being read by the kernel (loss wrong, grad correct).
        for i, (v0, v1) in enumerate(tiles):
            # Current stream: matmul, wait for kernel(i-NSLOT) before reusing the slot
            if i >= NSLOT:
                cur.wait_event(ev_k[i - NSLOT])
            if v1 - v0 == vt:
                torch.mm(hidden, weight[v0:v1].t(), out=slots[i % NSLOT])
            else:
                slots[i % NSLOT] = hidden @ weight[v0:v1].t()
            ev_mm[i].record(cur)
            # Vector stream: ordered tile kernel execution (online softmax state is sequential)
            with switch_to_specified_stream(s_vec):
                s_vec.wait_event(ev_mm[i])
                tile = slots[i % NSLOT]
                if store_logits:
                    _fwd_tile_store_kernel[(triton.cdiv(N, 32),)](
                        tile, logits_buf, labels, m, s, correct,
                        N, v1 - v0, v0,
                        tile.stride(0), logits_buf.stride(0),
                        IGNORE_INDEX=ignore_index,
                        BR=32, BV=256, num_warps=8,
                    )
                else:
                    _fwd_tile_kernel[(triton.cdiv(N, 32),)](
                        tile, labels, m, s, correct,
                        N, v1 - v0, v0,
                        tile.stride(0),
                        IGNORE_INDEX=ignore_index,
                        BR=32, BV=256, num_warps=8,
                    )
                ev_k[i].record(s_vec)

        cur.wait_event(ev_k[-1])
        lse = m + torch.log(s)
        valid = labels != ignore_index
        loss = torch.where(valid, lse - correct, torch.zeros_like(lse)).sum()

        ctx.save_for_backward(hidden, weight, labels, lse, logits_buf)
        ctx.vt = vt
        ctx.ignore_index = ignore_index
        ctx.store_logits = store_logits
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, labels, lse, logits_buf = ctx.saved_tensors
        N, D = hidden.shape
        V = weight.shape[0]
        vt = ctx.vt
        device = hidden.device
        store_logits = ctx.store_logits

        tiles = _tile_ranges(V, vt)
        T = len(tiles)
        cur = get_current_stream()
        s_vec = _get_vector_stream(device)
        if store_logits:
            ev_start = create_event()
            ev_start.record(cur)

        grad_e = torch.zeros(N, D, dtype=torch.float32, device=device)
        grad_c = torch.empty(V, D, dtype=weight.dtype, device=device)
        slots = [torch.empty(N, vt, dtype=hidden.dtype, device=device) for _ in range(NSLOT)]
        ev_mm = [create_event() for _ in range(T)] if not store_logits else None
        ev_k = [create_event() for _ in range(T)]
        ev_g = [create_event() for _ in range(T)] if store_logits else None

        if not store_logits:
            # Prefetch tile 0's recompute matmul
            v0, v1 = tiles[0]
            if v1 - v0 == vt:
                torch.mm(hidden, weight[v0:v1].t(), out=slots[0])
            else:
                slots[0] = hidden @ weight[v0:v1].t()
            ev_mm[0].record(cur)

        if store_logits:
            with switch_to_specified_stream(s_vec):
                s_vec.wait_event(ev_start)

        for i, (v0, v1) in enumerate(tiles):
            # Prefetch tile i+1's recompute matmul
            if not store_logits and i + 1 < T:
                nv0, nv1 = tiles[i + 1]
                slot = slots[(i + 1) % NSLOT]
                if nv1 - nv0 == vt:
                    torch.mm(hidden, weight[nv0:nv1].t(), out=slot)
                else:
                    # Tail tile: non-contiguous out, allocate new tensor
                    slots[(i + 1) % NSLOT] = hidden @ weight[nv0:nv1].t()
                ev_mm[i + 1].record(cur)

            # Vector stream: tile kernel writes p in-place into the slot
            with switch_to_specified_stream(s_vec):
                tile = slots[i % NSLOT]
                if store_logits:
                    if i >= NSLOT:
                        s_vec.wait_event(ev_g[i - NSLOT])
                    _bwd_tile_load_kernel[(triton.cdiv(N, 32),)](
                        logits_buf, tile, labels, lse,
                        N, v1 - v0, v0,
                        logits_buf.stride(0), tile.stride(0),
                        IGNORE_INDEX=ctx.ignore_index,
                        BR=32, BV=256, num_warps=8,
                    )
                else:
                    s_vec.wait_event(ev_mm[i])
                    _bwd_tile_kernel[(triton.cdiv(N, 32),)](
                        tile, labels, lse,
                        N, v1 - v0, v0,
                        tile.stride(0),
                        IGNORE_INDEX=ctx.ignore_index,
                        BR=32, BV=256, num_warps=8,
                    )
                ev_k[i].record(s_vec)

            # Current stream: wait kernel(i) -> dC matmul -> dE addmm
            cur.wait_event(ev_k[i])
            tile = slots[i % NSLOT][:, : v1 - v0] if v1 - v0 < vt else slots[i % NSLOT]
            # grad_c[v0:v1] is written exactly once per backward (each tile covers a
            # distinct vocab range), so weight-dtype storage is safe and avoids the
            # fp32 intermediate + trailing dtype cast.
            torch.mm(tile.t(), hidden, out=grad_c[v0:v1])
            torch.addmm(grad_e, tile, weight[v0:v1], out=grad_e)
            if store_logits:
                ev_g[i].record(cur)

        grad_e = grad_e.to(hidden.dtype)
        if not torch.equal(grad_output, torch.tensor(1.0, device=device)):
            grad_e = grad_e * grad_output
            grad_c = grad_c * grad_output
        return grad_e, grad_c, None, None, None, None
