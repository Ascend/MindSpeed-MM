# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Unit tests for the packed micro-batch guard.

Packed rows carry per-row ``position_ids`` / ``cu_seqlens`` whose lengths differ
across the batch, and the base ``DataCollatorForSeq2Seq`` forwards unknown fields
to ``tokenizer.pad``, which cannot pad them. Packing therefore runs with
``micro_batch_size == 1``; a multi-row packed batch must be rejected with an
actionable message before the base collator is reached.
"""

import pytest

from mindspeed_mm.fsdp.data.data_utils.func_utils.collator import (
    IGNORE_INDEX,
    MultiModalDataCollatorForSeq2Seq,
    reject_multi_row_packed_batch,
)


def _packed_row(input_ids, position_ids, cu_seqlens):
    return {
        "input_ids": list(input_ids),
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(input_ids),
        "position_ids": list(position_ids),
        "cu_seqlens": list(cu_seqlens),
    }


def _plain_row(input_ids):
    return {
        "input_ids": list(input_ids),
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(input_ids),
    }


def test_single_packed_row_is_allowed():
    reject_multi_row_packed_batch([_packed_row([1, 2, 3, 4], [0, 1, 0, 1], [0, 2, 4])])


def test_multi_row_packed_batch_is_rejected():
    rows = [
        _packed_row([1, 2, 3, 4], [0, 1, 0, 1], [0, 2, 4]),
        _packed_row([5, 6, 7], [0, 1, 0], [0, 1, 3]),
    ]
    with pytest.raises(ValueError) as excinfo:
        reject_multi_row_packed_batch(rows)
    message = str(excinfo.value)
    assert "micro_batch_size == 1" in message
    assert "cutoff_len" in message


def test_cu_seqlens_without_position_ids_is_rejected():
    rows = [
        {"input_ids": [1, 2], "cu_seqlens": [0, 2]},
        {"input_ids": [3], "cu_seqlens": [0, 1]},
    ]
    with pytest.raises(ValueError, match="micro_batch_size == 1"):
        reject_multi_row_packed_batch(rows)


def test_unpacked_batch_is_allowed():
    reject_multi_row_packed_batch([_plain_row([1, 2, 3, 4]), _plain_row([5, 6, 7])])


def test_mixed_batch_is_left_to_the_mixing_check():
    # One packed row plus one plain row: the helper stays silent and the existing
    # "Packed and unpacked samples cannot be mixed" check reports it later.
    reject_multi_row_packed_batch(
        [_packed_row([1, 2, 3, 4], [0, 1, 0, 1], [0, 2, 4]), _plain_row([5, 6])]
    )


def test_empty_batch_is_allowed():
    reject_multi_row_packed_batch([])


class _DummyTokenizer:
    pad_token_id = 0
    padding_side = "right"
    model_input_names = ["input_ids", "attention_mask"]


class _DummyMMPlugin:
    image_token = None
    audio_token = None


class _DummyTemplate:
    mm_plugin = _DummyMMPlugin()


def _make_collator():
    return MultiModalDataCollatorForSeq2Seq(
        tokenizer=_DummyTokenizer(),
        template=_DummyTemplate(),
        model=None,
        label_pad_token_id=IGNORE_INDEX,
        text_only=True,
    )


def test_collator_rejects_multi_row_packed_batch_before_base_collator():
    collator = _make_collator()
    rows = [
        _packed_row([1, 2, 3, 4], [0, 1, 0, 1], [0, 2, 4]),
        _packed_row([5, 6, 7], [0, 1, 0], [0, 1, 3]),
    ]
    with pytest.raises(ValueError, match="micro_batch_size == 1"):
        collator(rows)
