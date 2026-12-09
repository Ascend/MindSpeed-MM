"""White-box tests for SwapCore's stream/event anchoring.

D2H is ordered after the handle's put event (recorded at put, the contract
point where the tensor's content becomes final), never after the
eviction-time ambient stream. Release ordering anchors the put stream (the
HBM block returns to its allocation pool, which the allocator binds to the
allocation stream's pool), never the release-time ambient; swap_in lands in
the put stream's pool with the H2D waiting the put stream; _wait_h2d settles
on both the consume stream and the put stream, so a zero-cost
REPLICATED eviction needs no wait of its own. These tests spy the
stream/event calls; they do not depend on race probabilities and need no
device.
"""
import contextlib

import pytest
import torch

from mindspeed_mm.fsdp.features.memory import swap_core as swap_core_mod
from mindspeed_mm.fsdp.features.memory import swap_manager as swap_manager_mod
from mindspeed_mm.fsdp.features.memory.swap_core import SwapCache, SwapHandle, SwapState
from mindspeed_mm.fsdp.features.memory.swap_manager import SwapManager
from mindspeed_mm.fsdp.params.feature_args import SwapPlanConfig


class _SpyEvent:
    def __init__(self):
        self.recorded_on = None
        self.wait_calls = []

    def record(self, stream):
        self.recorded_on = stream

    def wait(self, stream):
        self.wait_calls.append(stream)


class _SpyStream:
    def __init__(self, name):
        self.name = name
        self.wait_stream_calls = []
        self.wait_event_calls = []

    def wait_stream(self, stream):
        self.wait_stream_calls.append(stream)

    def wait_event(self, event):
        self.wait_event_calls.append(event)


class _FakeBuf:
    def __init__(self, state=None):
        self._state = state
        self.landing_allocated_on = None

    def store_from(self, tensor, non_blocking=True):
        pass

    def prepare_landing(self):
        if self._state is not None:
            self.landing_allocated_on = self._state['cur']
        return torch.zeros(16)

    def load_into(self, landing, non_blocking=True):
        return landing


class _FakeArena:
    def __init__(self, state=None):
        self._state = state
        self.buf = None

    def payload_bytes(self, tensor):
        return tensor.nbytes

    def register(self, tensor):
        self.buf = _FakeBuf(self._state)
        return self.buf

    def free(self, buf):
        pass


def _patch_stream_layer(monkeypatch):
    """Replace the device stream/event layer with spies; returns a mutable
    holder whose 'cur' is the ambient stream. switch_to_specified_stream
    really switches the ambient (and restores on exit)."""
    state = {'cur': _SpyStream('ambient-at-put')}
    monkeypatch.setattr(swap_core_mod, 'create_event', _SpyEvent)
    monkeypatch.setattr(swap_core_mod, 'get_current_stream',
                        lambda: state['cur'])

    @contextlib.contextmanager
    def _switch(stream):
        prev = state['cur']
        state['cur'] = stream
        try:
            yield
        finally:
            state['cur'] = prev

    monkeypatch.setattr(swap_core_mod, 'switch_to_specified_stream', _switch)
    return state


def test_put_anchor_captured_on_put_time_ambient(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    handle = SwapHandle(torch.zeros(16), h2d_stream=_SpyStream('swap'),
                        d2h_stream=_SpyStream('swap'), cpu_arena=_FakeArena())
    assert handle._put_stream is state['cur']
    assert handle._put_event.recorded_on is state['cur']


def test_swap_out_waits_put_event_not_eviction_ambient(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    d2h = _SpyStream('d2h')
    handle = SwapHandle(torch.zeros(16), h2d_stream=d2h, d2h_stream=d2h,
                        cpu_arena=_FakeArena())

    # Eviction fires later, under an unrelated ambient context (e.g. another
    # put inside a model stream region forked off the compute stream).
    state['cur'] = _SpyStream('ambient-at-eviction')
    handle.swap_out()

    assert d2h.wait_event_calls == [handle._put_event]
    assert d2h.wait_stream_calls == []


def test_wait_d2h_anchors_put_stream_under_foreign_ambient(monkeypatch):
    # Releasing (trim/clear) under a foreign ambient must still order
    # the put stream after the D2H read — the freed block returns to the
    # allocation stream's pool regardless of the free-time ambient.
    state = _patch_stream_layer(monkeypatch)
    put_stream = state['cur']
    swap = _SpyStream('swap')
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap,
                        cpu_arena=_FakeArena())
    handle.swap_out()

    foreign = _SpyStream('ambient-at-release')
    state['cur'] = foreign
    handle.wait()

    assert handle._d2h_event.wait_calls == [foreign, put_stream]
    assert handle.state() is SwapState.DDR_ONLY


def test_wait_d2h_single_stream_settles_once(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    put_stream = state['cur']
    swap = _SpyStream('swap')
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap,
                        cpu_arena=_FakeArena())
    handle.swap_out()

    handle.wait()  # same ambient as put: the put-stream anchor degenerates

    assert handle._d2h_event.wait_calls == [put_stream]


def _offloaded_handle(monkeypatch):
    """A handle whose tensor has reached DDR_ONLY (D2H settled at put)."""
    state = _patch_stream_layer(monkeypatch)
    swap = _SpyStream('swap')
    arena = _FakeArena(state)
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap,
                        cpu_arena=arena)
    handle.swap_out()
    handle.wait()
    assert handle.state() is SwapState.DDR_ONLY
    return state, swap, arena, handle


def test_swap_in_lands_in_put_stream_pool_and_waits_put_stream(monkeypatch):
    # The landing is allocated under the put stream's context (its pool),
    # and the H2D waits the put stream — never the consume-time ambient.
    state, swap, arena, handle = _offloaded_handle(monkeypatch)
    put_stream = state['cur']

    state['cur'] = _SpyStream('ambient-at-consume')
    handle.swap_in()

    assert arena.buf.landing_allocated_on is put_stream
    assert swap.wait_stream_calls == [put_stream]
    assert handle.state() is SwapState.H2D_IN_PROGRESS


def test_wait_h2d_dual_settle_covers_zero_cost_eviction(monkeypatch):
    # _wait_h2d settles on both the consume stream and the put
    # stream, so the later zero-cost REPLICATED eviction can drop the tensor
    # with no wait of its own.
    state, swap, arena, handle = _offloaded_handle(monkeypatch)
    put_stream = state['cur']

    consume = _SpyStream('ambient-at-consume')
    state['cur'] = consume
    handle.swap_in()
    handle.wait()

    assert handle._h2d_event.wait_calls == [consume, put_stream]
    assert handle.state() is SwapState.REPLICATED

    # Zero-cost eviction: no D2H issued, no further ordering edges.
    handle.swap_out()
    assert handle.state() is SwapState.DDR_ONLY
    assert len(handle._d2h_event.wait_calls) == 1  # only the settle above
    assert swap.wait_event_calls == [handle._put_event]


def test_consume_d2h_in_progress_settles_both_and_accounts(monkeypatch):
    # consume() from D2H_IN_PROGRESS: the tensor is captured before clear and
    # handed out with BOTH orderings settled (consume stream for the
    # consumer, put stream for the pool the block returns to); accounting
    # releases both sides and the handle ends EMPTY.
    state = _patch_stream_layer(monkeypatch)
    put_stream = state['cur']
    swap = _SpyStream('swap')
    handle = SwapHandle(torch.zeros(16), h2d_stream=swap, d2h_stream=swap,
                        cpu_arena=_FakeArena())
    handle.swap_out()

    consume = _SpyStream('ambient-at-consume')
    state['cur'] = consume
    tensor, delta = handle.consume()

    assert tensor is not None
    assert handle._d2h_event.wait_calls == [consume, put_stream]
    assert handle.state() is SwapState.EMPTY
    assert (delta.hbm, delta.ddr) == (-64, -64)  # float32 zeros(16) = 64 B


def _cache_with_resident_and_offloaded_handles(monkeypatch, prefetch_capacity_bytes):
    state = _patch_stream_layer(monkeypatch)
    monkeypatch.setattr(swap_core_mod, 'IS_DEVICE_AVAILABLE', True)
    swap = _SpyStream('swap')
    cache = SwapCache(
        capacity_bytes=128,
        soft_limit_bytes=128,
        h2d_stream=swap,
        d2h_stream=swap,
        cpu_arena=_FakeArena(state),
        prefetch_capacity_bytes=prefetch_capacity_bytes,
    )
    resident = cache.put(torch.zeros(16))
    offloaded = cache.put(torch.zeros(16))
    cache._evict(offloaded)
    cache._wait_oldest_d2h()

    assert resident.state() is SwapState.HBM_ONLY
    assert offloaded.state() is SwapState.DDR_ONLY
    assert (cache.hbm_bytes, cache.ddr_bytes) == (64, 64)
    cache._transitions = [0, 1]
    cache._is_first_iter = False
    return cache, resident, offloaded


def test_default_prefetch_budget_uses_capacity(monkeypatch):
    cache, _, offloaded = _cache_with_resident_and_offloaded_handles(monkeypatch, None)

    cache._prefetch_chain()

    assert cache.prefetch_capacity_bytes == cache.capacity_bytes == 128
    assert offloaded.state() is SwapState.H2D_IN_PROGRESS
    assert cache.hbm_bytes == 128
    assert cache.hbm_bytes <= cache.capacity_bytes
    assert cache._iter_stats['prefetch_issued'] == 1


def test_prefetch_budget_can_be_tighter_than_cache_capacity(monkeypatch):
    cache, _, offloaded = _cache_with_resident_and_offloaded_handles(monkeypatch, 64)

    cache._prefetch_chain()

    assert cache.prefetch_capacity_bytes < cache.capacity_bytes
    assert offloaded.state() is SwapState.DDR_ONLY
    assert cache.hbm_bytes == 64
    assert cache._iter_stats['prefetch_issued'] == 0
    assert cache._iter_stats['prefetch_skip_capacity'] == 1


def test_zero_prefetch_budget_rejects_only_prefetch(monkeypatch):
    cache, resident, offloaded = _cache_with_resident_and_offloaded_handles(monkeypatch, 0)

    cache._prefetch_chain()

    assert offloaded.state() is SwapState.DDR_ONLY
    assert cache._iter_stats['prefetch_skip_capacity'] == 0

    cache.enable_prefetch = False
    tensor = cache.pop(offloaded)
    assert tensor is not None
    assert resident.state() is SwapState.HBM_ONLY
    assert cache.hbm_bytes == 64
    assert cache.ddr_bytes == 0


def test_zero_prefetch_budget_does_not_scan_resident_chain(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    monkeypatch.setattr(swap_core_mod, 'IS_DEVICE_AVAILABLE', True)
    swap = _SpyStream('swap')
    handle_count = 64
    cache = SwapCache(
        capacity_bytes=handle_count * 64,
        soft_limit_bytes=handle_count * 64,
        h2d_stream=swap,
        d2h_stream=swap,
        cpu_arena=_FakeArena(state),
        prefetch_capacity_bytes=0,
    )
    handles = [cache.put(torch.zeros(16)) for _ in range(handle_count)]
    assert all(handle.state() is SwapState.HBM_ONLY for handle in handles)
    cache._transitions = list(range(handle_count))
    cache._is_first_iter = False

    checked_handles = []
    is_available_in_hbm = SwapHandle.is_available_in_hbm

    def checked_is_available_in_hbm(handle):
        checked_handles.append(handle)
        return is_available_in_hbm(handle)

    monkeypatch.setattr(SwapHandle, 'is_available_in_hbm', checked_is_available_in_hbm)

    for handle in handles:
        assert cache.pop(handle) is not None

    assert checked_handles == handles
    assert cache._iter_stats['prefetch_issued'] == 0
    assert cache._iter_stats['prefetch_skip_capacity'] == 0
    assert cache._iter_stats['ddr_load'] == 0
    assert cache._iter_stats['hbm_hit'] == handle_count


def test_prefetch_budget_over_capacity_is_accepted(monkeypatch):
    monkeypatch.setattr(swap_core_mod, 'IS_DEVICE_AVAILABLE', True)
    swap = _SpyStream('swap')

    cache = SwapCache(
        capacity_bytes=64,
        h2d_stream=swap,
        d2h_stream=swap,
        cpu_arena=_FakeArena(),
        prefetch_capacity_bytes=128,
    )
    assert cache.capacity_bytes == 64
    assert cache.prefetch_capacity_bytes == 128


def test_zero_byte_payload_prefetch_preserves_byte_accounting(monkeypatch):
    state = _patch_stream_layer(monkeypatch)
    monkeypatch.setattr(swap_core_mod, 'IS_DEVICE_AVAILABLE', True)
    swap = _SpyStream('swap')
    cache = SwapCache(
        capacity_bytes=64,
        h2d_stream=swap,
        d2h_stream=swap,
        cpu_arena=_FakeArena(state),
        prefetch_capacity_bytes=64,
    )
    handle = cache.put(torch.zeros(0))
    cache._evict(handle)
    cache._wait_oldest_d2h()
    cache._transitions = [0, 0]

    cache._prefetch_chain()

    assert handle.state() is SwapState.H2D_IN_PROGRESS
    assert cache._iter_stats['prefetch_issued'] == 1
    assert cache._iter_stats['prefetch_skip_capacity'] == 0
    assert (cache.hbm_bytes, cache.ddr_bytes) == (0, 0)


def test_swap_manager_converts_prefetch_rate_to_bytes(monkeypatch):
    class _FakeCache:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(swap_manager_mod, 'SwapCache', _FakeCache)
    plan = SwapPlanConfig(capacity_mb=14000, keep_rate=0.25, prefetch_rate=0.5)

    cache = SwapManager(plan).get_cache()

    assert cache.kwargs['capacity_bytes'] == 14000 * 1024 * 1024
    assert cache.kwargs['soft_limit_bytes'] == 3500 * 1024 * 1024
    assert cache.kwargs['prefetch_capacity_bytes'] == 7000 * 1024 * 1024


@pytest.mark.parametrize('rate', [-0.1, 1.1, float('nan'), float('inf'), float('-inf')])
def test_prefetch_rate_rejects_invalid_values(rate):
    with pytest.raises(ValueError, match='prefetch_rate'):
        SwapPlanConfig(prefetch_rate=rate)


@pytest.mark.parametrize('rate', [0.0, 1.0])
def test_prefetch_rate_accepts_boundaries(rate):
    assert SwapPlanConfig(prefetch_rate=rate).prefetch_rate == rate
