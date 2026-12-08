# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Model-specific NPU attention and context-parallel forwards for InternVL3.5."""

import logging
import types

import torch
import torch.distributed as dist
import torch.utils.checkpoint
import torch_npu
from typing import Optional, Union

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeDecoderLayer,
    Qwen3MoeMLP,
    Qwen3MoeRMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.modeling_outputs import (
    BaseModelOutput,
    MoeModelOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from mindspeed.fsdp.utils.log import print_rank
from mindspeed_mm.fsdp.distributed.context_parallel.communication import (
    all_to_all,
    gather_forward_split_backward,
    gather_forward_split_backward_with_cp,
    split_forward_gather_backward_with_cp,
)
from mindspeed_mm.fsdp.distributed.parallel_state import get_parallel_state


logger = logging.getLogger(__name__)

_QWEN3_MOE_ATTENTION_FORWARD = Qwen3MoeAttention.forward


def _is_cp_training() -> bool:
    """Return True if any context-parallel axis (Ulysses/ring) is larger than 1."""
    if not dist.is_initialized():
        return False
    parallel_state = get_parallel_state()
    # Check concrete axes because older meshes lack a flat CP dimension.
    return parallel_state.is_ulysses_enable() or parallel_state.is_ring_enable()


def _aggregate_cp_loss(loss: torch.Tensor) -> torch.Tensor:
    """Sum local CP losses, falling back to Ulysses and ring groups."""
    if not _is_cp_training():
        return loss

    parallel_state = get_parallel_state()
    try:
        cp_group = parallel_state.get_cp_group()
    except (KeyError, RuntimeError):
        cp_group = None

    if cp_group is not None:
        # Gather local contributions; autograd returns gradients to their source ranks.
        return gather_forward_split_backward(loss.unsqueeze(0), cp_group, dim=0).sum()

    # Fall back to both concrete groups for mixed Ulysses/ring layouts.
    gathered = loss.unsqueeze(0)
    if parallel_state.is_ulysses_enable():
        gathered = gather_forward_split_backward(
            gathered, parallel_state.get_ulysses_group(), dim=0
        )
    if parallel_state.is_ring_enable():
        gathered = gather_forward_split_backward(
            gathered, parallel_state.get_ring_group(), dim=0
        )
    return gathered.sum()


# Vision sequence lengths include the class token; per_visual records image boundaries.
_VISUAL_SEQ_LEN = None
_VISUAL_PER_SEQ_LEN = None


def get_seq_len(seq_type: str = None):
    if seq_type == "visual":
        return _VISUAL_SEQ_LEN
    if seq_type == "per_visual":
        return _VISUAL_PER_SEQ_LEN
    raise ValueError(f"Invalid sequence type: '{seq_type}'. Expected 'visual' or 'per_visual'.")


def set_seq_len(seq_type: str = None, seq_len: Optional[Union[int, list]] = None) -> None:
    if seq_type == "visual":
        global _VISUAL_SEQ_LEN
        _VISUAL_SEQ_LEN = seq_len
    elif seq_type == "per_visual":
        global _VISUAL_PER_SEQ_LEN
        _VISUAL_PER_SEQ_LEN = seq_len
    else:
        raise ValueError(f"Invalid sequence type: '{seq_type}'. Expected 'visual' or 'per_visual'.")


def _internvl3_5_moe_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_values=None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
):
    """Run Qwen3-MoE attention with the global mask under CP."""
    if not _is_cp_training():
        # Use upstream attention when no CP communication is needed.
        return _QWEN3_MOE_ATTENTION_FORWARD(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )

    # Convert [batch, local_sequence, hidden] to BNSD attention layout.
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    # Positions retain their global indices after the CP split.
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        # Preserve the upstream cache update for evaluation.
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    # CP requires the registered flash_attention_2 implementation.
    attention_interface = eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        # The kernel needs the full sequence length to construct the causal mask.
        ring_in_bnsd=True,
        is_causal=True,
        total_seq_len=self._internvl3_5_total_seq_len,
        seq_split_lens=None,
        **kwargs,
    )
    # Restore BNSD back to [batch, local_sequence, hidden], then apply o_proj.
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def _internvl3_5_moe_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> torch.Tensor:
    """Unwrap FSDP2 attention outputs while preserving decoder layer order."""
    # Attention: pre-norm, attention, residual.
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    attention_result = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        cache_position=cache_position,
        **kwargs,
    )
    if not isinstance(attention_result, tuple) or len(attention_result) != 2:
        raise TypeError(
            "InternVL3.5 attention must return (Tensor, attention_weights), got "
            f"{type(attention_result)!r}"
        )
    hidden_states, _ = attention_result
    if isinstance(hidden_states, tuple):
        if len(hidden_states) != 2 or not isinstance(hidden_states[0], torch.Tensor):
            raise TypeError(
                "InternVL3.5 FSDP2 attention wrapper must return "
                "((Tensor, attention_weights), auxiliary)"
            )
        hidden_states = hidden_states[0]
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError(
            "InternVL3.5 attention hidden states must be a Tensor, got "
            f"{type(hidden_states)!r}"
        )
    hidden_states = residual + hidden_states

    # MLP: post-norm, MLP/MoE, residual.
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    # Sparse MoE returns hidden states and router logits; dense MLP returns a tensor.
    if isinstance(hidden_states, tuple):
        hidden_states, _ = hidden_states
    return residual + hidden_states


def _internvl3_5_qwen_model_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    cache_position=None,
    **kwargs,
):
    """Build the global causal mask before splitting tokens across CP ranks."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    # InternVL supplies embeddings after replacing image placeholders.
    if use_cache and past_key_values is None:
        past_key_values = DynamicCache(config=self.config)
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    # Follow upstream defaults for cache positions and token positions.
    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    # Build the global mask before splitting embeddings.
    mask_function = (
        create_causal_mask
        if self.config.sliding_window is None
        else create_sliding_window_causal_mask
    )
    causal_mask = mask_function(
        config=self.config,
        input_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache_position=cache_position,
        past_key_values=past_key_values,
        position_ids=position_ids,
    )

    total_seq_len = inputs_embeds.shape[1]
    if _is_cp_training():
        # Keep the global sequence length available to each attention layer.
        for layer in self.layers[: self.config.num_hidden_layers]:
            layer.self_attn._internvl3_5_total_seq_len = total_seq_len
        # Split tokens in forward and gather their gradients in backward.
        position_ids = split_forward_gather_backward_with_cp(position_ids, dim=1)
        inputs_embeds = split_forward_gather_backward_with_cp(inputs_embeds, dim=1)

    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)
    # Decoder attention consumes local tokens and the global mask.
    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        hidden_states = decoder_layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

    hidden_states = self.norm(hidden_states)
    return MoeModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )


def _internvl3_5_vision_attention_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """NPU fused InternViT attention, with Ulysses communication under vision CP."""
    B, N, C = hidden_states.shape
    qkv = self.qkv(hidden_states).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)  # [num_images, num_heads, local_tokens, head_dim]

    if self.qk_normalization:
        # Upstream Q/K normalization spans the full embedding dimension.
        q = self.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B, N, self.num_heads, -1).transpose(1, 2)
        k = self.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B, N, self.num_heads, -1).transpose(1, 2)

    # Combine Q/K/V into one all-to-all: split heads and gather in-image tokens.
    vision_cp = _is_cp_training() and not get_parallel_state().is_ring_enable()
    if vision_cp:
        ulysses_group = get_parallel_state().get_ulysses_group()
        full_seq_len = get_seq_len("visual")
        qkv_heads = torch.stack((q, k, v), dim=1)
        qkv_heads = all_to_all(qkv_heads, ulysses_group, scatter_dim=2, gather_dim=3, gather_size=full_seq_len)
        q, k, v = qkv_heads.unbind(1)

    # Use non-causal fused attention on full in-image sequences in BNSD layout.
    attn_output = torch_npu.npu_fusion_attention(
        q, k, v,
        q.shape[1],
        "BNSD",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        scale=self.scale,
        keep_prob=1.0 - (self.attn_drop.p if self.training else 0.0),
        inner_precise=0,
        sparse_mode=0,
    )[0]  # [num_images, num_heads // cp_size, full_seq_len, head_dim]

    # Scatter tokens back to their source rank and gather all heads.
    if vision_cp:
        attn_output = all_to_all(attn_output, ulysses_group, scatter_dim=2, gather_dim=1)
    attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(attn_output))


def _internvl3_5_vision_encoder_forward(
    self,
    inputs_embeds,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
):
    """Split in-image tokens for Ulysses CP and gather encoder outputs."""
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    num_images, tokens_per_image, _ = inputs_embeds.shape
    # Include class tokens in the image boundaries.
    set_seq_len("visual", tokens_per_image)
    set_seq_len("per_visual", [tokens_per_image] * num_images)
    # Split image tokens in forward and gather gradients in backward.
    hidden_states = split_forward_gather_backward_with_cp(inputs_embeds, dim=1)

    encoder_states = () if output_hidden_states else None
    for encoder_layer in self.layers:
        if output_hidden_states:
            # Return full sequences when intermediate hidden states are requested.
            encoder_states = encoder_states + (
                gather_forward_split_backward_with_cp(
                    hidden_states, dim=1, gather_size=get_seq_len("visual")
                ),
            )
        if self.gradient_checkpointing and self.training:
            layer_outputs = torch.utils.checkpoint.checkpoint(
                encoder_layer,
                hidden_states,
            )
        else:
            layer_outputs = encoder_layer(
                hidden_states,
            )
        hidden_states = layer_outputs

    # Gather full images before class-token removal, pixel shuffle, and projection.
    hidden_states = gather_forward_split_backward_with_cp(
        hidden_states, dim=1, gather_size=get_seq_len("visual")
    )

    if output_hidden_states:
        encoder_states = encoder_states + (hidden_states,)

    if not return_dict:
        return tuple(v for v in [hidden_states, encoder_states] if v is not None)
    return BaseModelOutput(
        last_hidden_state=hidden_states, hidden_states=encoder_states
    )


def _internvl3_5_moe_decoder_layer_init(self, config, layer_idx):
    """Build decoder layers with fused experts and upstream sparse-layer placement."""
    # Defer the import to avoid the modeling/patch module cycle.
    from mindspeed_mm.fsdp.models.internvl3_5.modeling_internvl3_5 import (
        InternVL3_5MoeSparseMoeBlock,
    )
    super(Qwen3MoeDecoderLayer, self).__init__()
    self.hidden_size = config.hidden_size
    self.self_attn = Qwen3MoeAttention(config, layer_idx)
    # Match upstream sparse-layer placement.
    is_sparse_layer = (
        layer_idx not in config.mlp_only_layers
        and config.num_experts > 0
        and (layer_idx + 1) % config.decoder_sparse_step == 0
    )
    if is_sparse_layer:
        self.mlp = InternVL3_5MoeSparseMoeBlock(config)
    else:
        self.mlp = Qwen3MoeMLP(
            config, intermediate_size=config.intermediate_size
        )
    self.input_layernorm = Qwen3MoeRMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.post_attention_layernorm = Qwen3MoeRMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )


def apply_internvl35_npu_patch(model):
    """Install every runtime patch on a built InternVLChatModel instance."""
    # Defer the import to avoid the modeling/patch module cycle.
    from mindspeed_mm.fsdp.models.internvl3_5.modeling_internvl3_5 import (
        InternVL3_5MoeSparseMoeBlock,
    )

    requested_attention = getattr(model.config, "fsdp_attn_implementation", "eager")
    if requested_attention not in ("eager", "flash_attention_2"):
        raise ValueError(f"InternVL3.5 NPU attention supports eager/flash_attention_2, got {requested_attention}")
    if _is_cp_training() and requested_attention != "flash_attention_2":
        raise ValueError("InternVL3.5 CP requires flash_attention_2")
    model.config.llm_config._attn_implementation = requested_attention
    model.language_model.config._attn_implementation = requested_attention
    model.language_model.model.config._attn_implementation = requested_attention
    if requested_attention == "flash_attention_2":
        for layer in model.vision_model.encoder.layers:
            layer.attn.forward = types.MethodType(_internvl3_5_vision_attention_forward, layer.attn)
    print_rank(logger.info, f"[internvl3.5] attention text={requested_attention} vision={'npu_fusion_attention' if requested_attention == 'flash_attention_2' else 'eager'}")

    for layer in model.language_model.model.layers:
        # Bind attention on each instance without changing the Transformers class.
        layer.self_attn._internvl3_5_total_seq_len = None
        layer.self_attn.config._attn_implementation = requested_attention
        layer.self_attn.forward = types.MethodType(
            _internvl3_5_moe_attention_forward, layer.self_attn
        )
        # Unwrap the auxiliary output attached by FSDP2 attention hooks.
        layer.forward = types.MethodType(
            _internvl3_5_moe_decoder_layer_forward, layer
        )
    # Build the global mask before the CP split.
    model.language_model.model.forward = types.MethodType(
        _internvl3_5_qwen_model_forward, model.language_model.model
    )
    if _is_cp_training() and not get_parallel_state().is_ring_enable():
        # Split image tokens inside the vision encoder for Ulysses CP.
        for layer in model.vision_model.encoder.layers:
            layer.attn.forward = types.MethodType(
                _internvl3_5_vision_attention_forward, layer.attn
            )
        model.vision_model.encoder.forward = types.MethodType(
            _internvl3_5_vision_encoder_forward, model.vision_model.encoder
        )
    elif _is_cp_training():
        # Ring CP needs a length divisible by 2 * ring_size; replicate the 1025-token ViT.
        print_rank(
            logger.warning,
            "[internvl3.5] ring CP does not support token-level vision CP; "
            "fall back to replicated ViT on every CP rank.",
        )
