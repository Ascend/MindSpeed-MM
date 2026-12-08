# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""InternVL3.5 model adapter with fused experts and native FSDP2 loss handling."""

import logging
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
from torch.distributed._tensor import DTensor

from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeDecoderLayer

from internvl.configuration_internvl_chat import InternVLChatConfig
from internvl.modeling_internvl_chat import InternVLChatModel as _InternVLChatModel

from mindspeed.fsdp.utils.log import print_rank
from mindspeed_mm.fsdp.loss.loss_func import build_loss_func
from mindspeed_mm.fsdp.params.parallel_args import EPPlanConfig
from mindspeed_mm.fsdp.utils.register import model_register
from mindspeed_mm.fsdp.models.internvl3_5.npu_patch import (
    _aggregate_cp_loss,
    _internvl3_5_moe_decoder_layer_init,
    _is_cp_training,
    apply_internvl35_npu_patch,
)
from mindspeed_mm.fsdp.ops.npu_patch.npu_fused_operator import fused_moe_forward_npu


logger = logging.getLogger(__name__)

# Register the local config so ModelHub uses its Transformers construction
# path and applies feature settings, including the configured loss reduction.
AutoConfig.register(InternVLChatConfig.model_type, InternVLChatConfig)


class InternVL3_5MoeTextExperts(nn.Module):
    """Store flattened expert weights for checkpoint loading and grouped GEMM."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.expert_dim = config.moe_intermediate_size
        # Fuse gate/up along the output dimension: [hidden_size, 2 * expert_dim].
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts * self.hidden_size, 2 * self.expert_dim)
        )
        # The down projection of one expert has shape [expert_dim, hidden_size].
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts * self.expert_dim, self.hidden_size)
        )

    def _view_expert_weights(self):
        """View the local expert shard as [experts, in_dim, out_dim]."""
        gate_up_proj = (
            self.gate_up_proj.to_local()
            if isinstance(self.gate_up_proj, DTensor)
            else self.gate_up_proj
        )
        down_proj = (
            self.down_proj.to_local()
            if isinstance(self.down_proj, DTensor)
            else self.down_proj
        )
        # Restore [local_experts, in_dim, out_dim] for the dispatcher.
        return (
            gate_up_proj.view(-1, self.hidden_size, 2 * self.expert_dim),
            down_proj.view(-1, self.expert_dim, self.hidden_size),
        )

    def forward(self, hidden_states, routing_weights, router_indices):
        gate_up_proj, down_proj = self._view_expert_weights()
        batch_size = hidden_states.shape[0]
        # Adapt flattened DCP parameters to the shared forward's 3-D weights.
        experts = SimpleNamespace(
            num_experts=self.num_experts,
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
        )
        next_states = fused_moe_forward_npu(
            experts,
            hidden_states.reshape(-1, self.hidden_size),
            routing_weights,
            router_indices,
        )
        return next_states.view(batch_size, -1, self.hidden_size)

    def ep_forward(
        self,
        hidden_states: torch.Tensor,
        routing_weights: torch.Tensor,
        router_indices: torch.Tensor,
        ep_group,
        ep_plan: EPPlanConfig,
    ) -> torch.Tensor:
        """Dispatch tokens with the native FSDP2 expert-parallel API."""
        from mindspeed_mm.fsdp.distributed.expert_parallel.ep_dispatcher import (
            ep_allgather_forward,
            ep_forward,
            ep_mc2_forward,
        )

        # Flatten tokens for dispatch and restore the input batch shape on return.
        batch_size = hidden_states.shape[0]
        input_dtype = hidden_states.dtype
        gate_up_proj, down_proj = self._view_expert_weights()
        # Reuse the dispatcher names supported by native FSDP2.
        dispatchers = {
            "alltoall": ep_forward,
            "allgather": ep_allgather_forward,
            "mc2": ep_mc2_forward,
        }
        if ep_plan.dispatcher not in dispatchers:
            raise NotImplementedError(
                f"EP dispatcher {ep_plan.dispatcher} is not implemented for InternVL3.5."
            )

        # Dispatch to the owning experts and restore token order.
        output = dispatchers[ep_plan.dispatcher](
            self.num_experts,
            routing_weights,
            router_indices,
            hidden_states.reshape(-1, self.hidden_size),
            fc1_weight=gate_up_proj.contiguous(),
            fc2_weight=down_proj.contiguous(),
            ep_group=ep_group,
            fused=ep_plan.use_npu_fused_ops,
        )
        return output.to(input_dtype).view(batch_size, -1, self.hidden_size)


class InternVL3_5MoeSparseMoeBlock(nn.Module):
    """Router and experts of one sparse Qwen3-MoE decoder MLP layer."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.top_k = config.num_experts_per_tok
        # Router: a bias-free linear layer scoring every expert for each token.
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = InternVL3_5MoeTextExperts(config)

    def forward(self, hidden_states):
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        # Compute routing softmax in FP32 for stable top-k selection.
        router_logits = self.gate(hidden_states)
        routing_weights = torch.nn.functional.softmax(
            router_logits, dim=-1, dtype=torch.float
        )
        routing_weights, router_indices = torch.topk(
            routing_weights, self.top_k, dim=-1
        )
        # Renormalize probabilities over the selected experts.
        routing_weights = routing_weights / routing_weights.sum(
            dim=-1, keepdim=True
        )
        routing_weights = routing_weights.to(hidden_states.dtype)
        # Restore the expert module input shape.
        hidden_states = hidden_states.reshape(
            batch_size, -1, self.hidden_size
        )
        return (
            self.experts(hidden_states, routing_weights, router_indices),
            router_logits,
        )


@model_register.register("internvl3_5")
class InternVLChatModel(_InternVLChatModel):
    """InternVL3.5 adapter for the pure/native FSDP2 trainer."""

    def __init__(self, *args, **kwargs):
        # Temporarily replace the decoder initializer during model construction.
        original_init = Qwen3MoeDecoderLayer.__init__
        Qwen3MoeDecoderLayer.__init__ = (
            _internvl3_5_moe_decoder_layer_init
        )
        try:
            super().__init__(*args, **kwargs)
        finally:
            Qwen3MoeDecoderLayer.__init__ = original_init
        # Framework feature configuration controls activation recomputation.
        self.vision_model.encoder.gradient_checkpointing = False
        print_rank(
            logger.info,
            "[internvl3.5] built fused Qwen3-MoE expert layout",
        )
        # The image token ID must match the processor and checkpoint.
        self.img_context_token_id = int(self.config.img_context_token_id)
        self._fsdp_loss_type = getattr(self.config, "fsdp_loss_type", "default")
        # Bind model-specific NPU and CP forwards.
        apply_internvl35_npu_patch(self)

    @classmethod
    def _from_config(cls, model_args, **kwargs):
        """Build from a local configuration for FSDP2 meta initialization."""
        # Accept either a config object or a local model path.
        if isinstance(model_args, PretrainedConfig):
            transformer_config = model_args
            model_options = None
        else:
            model_path = getattr(model_args, "model_name_or_path", None)
            if not model_path:
                raise ValueError("model.model_name_or_path must be configured")
            transformer_config = InternVLChatConfig.from_pretrained(
                model_path,
                local_files_only=True,
            )
            model_options = model_args

        # Disable the KV cache during training.
        transformer_config.use_cache = False
        transformer_config.llm_config.use_cache = False
        if model_options is not None:
            requested_layers = getattr(model_options, "num_hidden_layers", None)
            if requested_layers is not None:
                num_layers = int(requested_layers)
                checkpoint_layers = int(
                    transformer_config.llm_config.num_hidden_layers
                )
                if not 1 <= num_layers <= checkpoint_layers:
                    raise ValueError(
                        "model.num_hidden_layers must be between 1 and the "
                        f"checkpoint layer count ({checkpoint_layers}), got "
                        f"{num_layers}"
                    )
                # An explicit layer override loads the matching checkpoint prefix.
                transformer_config.llm_config.num_hidden_layers = num_layers
                if hasattr(transformer_config.llm_config, "max_window_layers"):
                    transformer_config.llm_config.max_window_layers = min(
                        transformer_config.llm_config.max_window_layers,
                        num_layers,
                    )
            image_context_token_id = getattr(
                model_options, "img_context_token_id", None
            )
            if image_context_token_id is None:
                raise ValueError("model.img_context_token_id must be configured")
            transformer_config.img_context_token_id = int(image_context_token_id)

        return cls(transformer_config, **kwargs)

    @staticmethod
    def overwrite_transformer_config(
        transformer_config, model_args, feature_args
    ):
        # Disable the KV cache during training.
        transformer_config.use_cache = False
        transformer_config.llm_config.use_cache = False
        # Pass trainer loss and attention settings through model construction.
        transformer_config.fsdp_loss_type = feature_args.loss_cfg.loss_type
        transformer_config.fsdp_attn_implementation = model_args.attn_implementation

        # Apply an explicit layer override; None preserves the checkpoint depth.
        requested_layers = getattr(model_args, "num_hidden_layers", None)
        if requested_layers is not None:
            num_layers = int(requested_layers)
            checkpoint_layers = int(
                transformer_config.llm_config.num_hidden_layers
            )
            if not 1 <= num_layers <= checkpoint_layers:
                raise ValueError(
                    "model.num_hidden_layers must be between 1 and the "
                    f"checkpoint layer count ({checkpoint_layers}), got "
                    f"{num_layers}"
                )
            transformer_config.llm_config.num_hidden_layers = num_layers
            if hasattr(transformer_config.llm_config, "max_window_layers"):
                transformer_config.llm_config.max_window_layers = min(
                    transformer_config.llm_config.max_window_layers,
                    num_layers,
                )

        # Match the image placeholder ID used by the processor.
        image_context_token_id = getattr(
            model_args, "img_context_token_id", None
        )
        if image_context_token_id is None:
            raise ValueError("model.img_context_token_id must be configured")
        transformer_config.img_context_token_id = int(image_context_token_id)
        return transformer_config

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        past_key_values=None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        """Replace image tokens and compute the configured FSDP2 loss."""
        # Replace image placeholders before entering the language decoder.
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()
        # Gathered visual features include only valid image entries.
        vit_embeds = self.extract_feature(pixel_values)[image_flags == 1]

        batch_size, seq_len, hidden_size = input_embeds.shape
        # Flatten for image replacement, then restore [batch, sequence, hidden].
        flat_embeds = input_embeds.reshape(batch_size * seq_len, hidden_size)
        selected = input_ids.reshape(batch_size * seq_len) == self.img_context_token_id
        if selected.sum() != vit_embeds.numel() // hidden_size:
            raise ValueError(
                "InternVL image token count does not match projected visual feature count: "
                f"tokens={selected.sum().item()}, features={vit_embeds.numel() // hidden_size}."
            )
        flat_embeds[selected] = vit_embeds.reshape(-1, hidden_size).to(flat_embeds.dtype)
        input_embeds = flat_embeds.reshape(batch_size, seq_len, hidden_size)

        # Pass hidden states directly to the ChunkLoss-wrapped lm_head.
        outputs = self.language_model.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=input_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state
        loss = None
        logits = None
        if labels is not None:
            loss_func = build_loss_func(
                loss_type=self._fsdp_loss_type,
                chunk_size=getattr(self, "chunk_size", None)
                if getattr(self, "enable_chunk_loss", False)
                else None,
                labels=labels,
            )
            if getattr(self, "enable_chunk_loss", False):
                # Compute logits and loss per chunk to avoid full-sequence logits.
                loss = self.language_model.lm_head(hidden_states, loss_func)
            else:
                logits = self.language_model.lm_head(hidden_states)
                loss = loss_func(logits, labels=labels)
        else:
            logits = self.language_model.lm_head(hidden_states)

        if loss is not None:
            # Sum local token-slice losses across CP ranks.
            loss = _aggregate_cp_loss(loss)

        if not return_dict:
            output = (logits, outputs.past_key_values, outputs.hidden_states, outputs.attentions)
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
