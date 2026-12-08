"""Unit tests for the chunked per-tensor norm helper (issue #859)."""

import pytest


def _torch():
    return pytest.importorskip("torch")


class TestForeachNormByChunkDispatch:
    def test_empty_list_returns_empty_list(self):
        pytest.importorskip("torch")
        from mindspeed_mm.fsdp.optimizer.norm_utils import foreach_norm_by_chunk

        assert foreach_norm_by_chunk([], 2.0) == []

    def test_cpu_fp32_matches_foreach_norm(self):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import foreach_norm_by_chunk

        tensors = [torch.randn(7), torch.randn(3, 5), torch.randn(2, 2, 3)]
        norms = foreach_norm_by_chunk(tensors, 2.0)
        reference = torch._foreach_norm(tensors, 2.0, dtype=torch.float32)

        for norm, ref in zip(norms, reference):
            assert torch.allclose(norm, ref, rtol=1e-6, atol=1e-7)

    def test_cpu_bf16_matches_foreach_norm_in_fp32(self):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import foreach_norm_by_chunk

        tensors = [torch.randn(7, dtype=torch.bfloat16), torch.randn(4, 3, dtype=torch.bfloat16)]
        norms = foreach_norm_by_chunk(tensors, 2.0)
        reference = torch._foreach_norm(tensors, 2.0, dtype=torch.float32)

        for norm, ref in zip(norms, reference):
            assert norm.dtype == torch.float32
            assert torch.allclose(norm, ref, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("bad_p", [0.0, -2.0, float("inf")])
    def test_rejects_non_finite_or_non_positive_p(self, bad_p):
        pytest.importorskip("torch")
        from mindspeed_mm.fsdp.optimizer.norm_utils import foreach_norm_by_chunk

        with pytest.raises(ValueError):
            foreach_norm_by_chunk([], bad_p)


class TestChunkedTensorNorm:
    @pytest.mark.parametrize("shape", [(1,), (5,), (3, 7), (0,)])
    @pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
    def test_matches_torch_norm_with_small_chunks(self, shape, p):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import _chunked_tensor_norm

        tensor = torch.randn(shape)
        got = _chunked_tensor_norm(tensor, p, chunk_elems=3, dtype=torch.float32)
        expected = torch.norm(tensor.to(torch.float32), p=p)

        assert torch.allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_bf16_input_is_computed_in_fp32(self):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import _chunked_tensor_norm

        tensor = torch.randn(11, dtype=torch.bfloat16)
        got = _chunked_tensor_norm(tensor, 2.0, chunk_elems=4, dtype=torch.float32)
        expected = torch.norm(tensor.to(torch.float32), p=2.0)

        assert got.dtype == torch.float32
        assert torch.allclose(got, expected, rtol=1e-3, atol=1e-3)

    def test_non_contiguous_input_matches_torch_norm(self):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import _chunked_tensor_norm

        tensor = torch.randn(6, 4).t()  # shape (4, 6), non-contiguous view
        assert not tensor.is_contiguous()

        got = _chunked_tensor_norm(tensor, 2.0, chunk_elems=5, dtype=torch.float32)
        expected = torch.norm(tensor.to(torch.float32), p=2.0)

        assert torch.allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_zero_numel_returns_zero(self):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import _chunked_tensor_norm

        got = _chunked_tensor_norm(torch.zeros(0), 2.0, chunk_elems=4, dtype=torch.float32)

        assert got.item() == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "make_tensor",
        [
            lambda torch: torch.randn(10),
            # shape (2, 10), non-contiguous, one dim-0 slice (10 elems) > chunk
            lambda torch: torch.randn(10, 2).t(),
        ],
        ids=["contiguous", "non_contiguous_wide_rows"],
    )
    def test_every_chunk_is_within_the_bound(self, monkeypatch, make_tensor):
        torch = _torch()
        import mindspeed_mm.fsdp.optimizer.norm_utils as norm_utils

        tensor = make_tensor(torch)
        original_norm = torch.norm

        def spy(value, *args, **kwargs):
            assert value.numel() <= 3
            return original_norm(value, *args, **kwargs)

        got = norm_utils._chunked_tensor_norm(tensor, 2.0, chunk_elems=3, dtype=torch.float32)
        expected = original_norm(tensor.to(torch.float32), p=2.0)

        assert torch.allclose(got, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("bad_chunk", [0, -1])
    def test_rejects_non_positive_chunk_elems(self, bad_chunk):
        torch = _torch()
        from mindspeed_mm.fsdp.optimizer.norm_utils import foreach_norm_by_chunk

        with pytest.raises(ValueError):
            foreach_norm_by_chunk([torch.randn(4)], 2.0, chunk_elems=bad_chunk)
