"""Mask helpers used by the Qwen4Exp generic MTP adapter."""

import copy

from transformers.masking_utils import create_causal_mask


def create_qwen4_exp_mtp_causal_mask(
    config,
    inputs_embeds,
    attention_mask=None,
    cache_position=None,
    past_key_values=None,
    position_ids=None,
    **kwargs,
):
    """Build an explicit additive causal mask required by the QSA indexer."""
    mask_config = copy.copy(config)
    mask_config._attn_implementation = "eager"
    return create_causal_mask(
        config=mask_config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=position_ids,
        allow_is_causal_skip=False,
        **kwargs,
    )
