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

# pylint: skip-file
import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional

from pydantic import model_validator

from mindspeed_mm.fsdp.config.arguments.base_args import BaseArguments
from .quantizer_args import QuantizerPlan, _coerce_quantizer_field


class SwapPlanConfig(BaseArguments):
    """Physical resources of the shared swap cache (HBM<->DDR async swap),
    owned by the SwapManager. Memory features (op replay, act stash, ...)
    obtain the shared cache from the manager as pure tenants.

    Execution is always asynchronous (swap stream + event ordering, no host
    block); hosts without a usable device fail fast at cache construction.
    capacity_mb selects the mode: <0 no management (pass-through), =0
    deterministic eviction (the compute stream waits the swap stream), >0
    asynchronous capacity management (default 1024)."""
    capacity_mb: float = field(
        default=1024.0,
        metadata={"help": "Shared HBM capacity budget (MiB) for payload references held by cache handles, extending device-block lifetimes until swap-out completion, eviction, or pop handoff. <0: no capacity management (pass-through, nothing is evicted); =0: every put evicts and the compute stream waits the swap stream (deterministic, no overlap); >0: asynchronous capacity management. Default 1024; tune to the per-step swap volume (a stash aiming to save HBM needs capacity below its evicted volume)."},
    )
    keep_rate: float = field(
        default=0.0,
        metadata={"help": "HBM retention ratio [0,1]: the soft limit is capacity x keep_rate, the line above which proactive eviction starts (projected reading, after in-flight D2H). 0 = evict right after put (max async D2H overlap); 1 = retain the full capacity budget, evict only when physically over capacity."},
    )
    enable_prefetch: bool = field(
        default=True,
        metadata={"help": "Whether enable transition-graph chain prefetch for the swap cache. Turn off (with fifo eviction) for structurally variable workloads: the graph is learned once from the first iteration's pop order."},
    )
    prefetch_rate: float = field(
        default=1.0,
        metadata={"help": "Chain-prefetch HBM budget as a multiplier of capacity_mb, in [0,1]. Prefetch admission keeps cache-held HBM within capacity_mb x prefetch_rate. 0 uses on-demand retrieval; 1 shares the capacity_mb limit. Ignored when capacity_mb < 0."},
    )
    cpu_arena_slab_size_mb: Optional[float] = field(
        default=2048.0,
        metadata={"help": "CPU slab arena slab size (MB). None selects the on-demand arena (per-tensor exact allocation, released immediately)."},
    )
    cpu_arena_pool_policy: str = field(
        default="standard",
        metadata={"help": "CPU arena pool policy: 'all' (retain all empty slabs), 'standard' (retain standard slabs, release oversized on empty), 'none' (release immediately). Only effective with cpu_arena_slab_size_mb."},
    )
    cpu_arena_preallocate_slabs: int = field(
        default=0,
        metadata={"help": "Number of standard CPU arena slabs to allocate and first-touch before the first training step. 0 disables preallocation. Requires a pooled arena and pool policy 'all' or 'standard'."},
    )
    pin_memory: bool = field(
        default=True,
        metadata={"help": "Whether arena slabs use pinned (page-locked) memory. False is the escape hatch when host pinned memory is exhausted; non-pinned copies then execute synchronously (torch behavior)."},
    )
    eviction_policy: Literal["fifo", "belady", "size_order"] = field(
        default="fifo",
        metadata={"help": "Swap cache eviction policy: 'fifo' or 'belady'. With keep_rate=0 (default) every put evicts everything and the two policies are equivalent; belady matters when keep_rate > 0 (evict the farthest-future use). 'size_order' evicts the largest payload first, so a byte budget is freed with the fewest copies (host issue economy); it matters under bursts (keep_rate > 0, prefetch backlog, hard-limit reclaim)."},
    )

    @model_validator(mode='after')
    def _check_rates(self):
        if not (0.0 <= self.keep_rate <= 1.0):
            raise ValueError(
                f"swap_plan.keep_rate must be in [0, 1], got {self.keep_rate}")
        if not math.isfinite(self.prefetch_rate) or not (0.0 <= self.prefetch_rate <= 1.0):
            raise ValueError(
                f"swap_plan.prefetch_rate must be in [0, 1], got {self.prefetch_rate}")
        return self

    @model_validator(mode='after')
    def _check_preallocate(self):
        if self.cpu_arena_preallocate_slabs < 0:
            raise ValueError(
                "swap_plan.cpu_arena_preallocate_slabs must be non-negative, "
                f"got {self.cpu_arena_preallocate_slabs}")
        if self.cpu_arena_preallocate_slabs:
            if self.cpu_arena_slab_size_mb is None:
                raise ValueError(
                    "swap_plan.cpu_arena_preallocate_slabs requires a pooled arena; "
                    "cpu_arena_slab_size_mb must not be null")
            if self.cpu_arena_pool_policy == "none":
                raise ValueError(
                    "swap_plan.cpu_arena_preallocate_slabs requires pool policy 'all' or 'standard'")
        return self


class OpReplayScopeConfig(BaseArguments):
    """One op-replay scope: a region (apply_modules) with its own op whitelist
    and RNG policy. Scopes are independent; nested zones resolve to the
    innermost scope, and a module matched by several scopes is patched by the
    first one in the list (list order = priority)."""
    name: Optional[str] = field(
        default=None,
        metadata={"help": "Scope label, used in logs only."},
    )
    apply_modules: List[str] = field(
        default_factory=list,
        metadata={"help": "Modules marking this replay zone. Must lie within the subtree of modules "
                          "covered by the enclosing recompute_plan.apply_modules (non-reentrant "
                          "checkpoint): the dispatch mode only activates inside checkpoint "
                          "boundaries, so zones outside coverage never replay."}
    )
    save_rng: bool = field(
        default=True,
        metadata={"help": "Whether record/replay post-op RNG snapshots for this scope's cached ops "
                          "(keeps the recompute RNG stream aligned with forward op by op)"},
    )
    cache_ops: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Whitelist of aten op names to cache in this scope (e.g. "
                          "['aten.mm.default', 'aten.linear.default']). None falls back to the "
                          "built-in default whitelist."},
    )
    pinned_ops: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Ops whose outputs op replay keeps in HBM itself, bypassing the swap "
                          "cache entirely (no put/pop, so no capacity accounting and no "
                          "quantization). Union with cache_ops: an op listed only here is still "
                          "replayed; overlap resolves to pinned. The tenant owns the footprint — "
                          "a one-time PINNED peak is logged."},
    )
    quantizer: Optional[QuantizerPlan] = field(
        default=None,
        metadata={"help": "Payload quantizer applied to this scope's cached op outputs; "
                          "None = no quantization (default, bit-exact). Registered names live "
                          "in mindspeed_mm/fsdp/features/memory/quantizer.py (e.g. 'int8_pertoken', "
                          "'fp8_blockwise' for fp8-e4m3 block-wise quantization). "
                          "Only the precision of the cached payload changes — which ops are "
                          "cached is decided by cache_ops alone."},
    )

    @model_validator(mode='before')
    @classmethod
    def _coerce_quantizer(cls, data):
        return _coerce_quantizer_field(data)


class RecomputePlanConfig(BaseArguments):
    """Configuration for recompute plan"""
    apply_modules: List[str] = field(
        default_factory=list,
        metadata={"help": "Recompute targets, auto-dispatched by format: "
                          "(1) module name pattern like 'model.layers.{*}' → wrap .forward; "
                          "(2) 'model.layers.{*}._attention_forward' → if the full pattern "
                          "matches no module, split at the last '.' and wrap the method on "
                          "each matched instance."},
    )
    use_reentrant: bool = False
    op_replay_scopes: List[OpReplayScopeConfig] = field(
        default_factory=list,
        metadata={"help": "Op replay (selective activation compression) scopes riding the recompute "
                          "boundary: each scope is (region x whitelist x save_rng). Non-empty "
                          "enables the feature; only effective with use_reentrant=false (it "
                          "activates via the non-reentrant checkpoint's context_fn). Nested zones "
                          "resolve to the innermost scope; overlapping scopes: first in the list wins."},
    )
    flatten_inputs: bool = field(
        default=False,
        metadata={"help": "Call-shape normalization at the non-reentrant checkpoint boundary: "
                          "the full (args, kwargs) input tree is flattened into unique leaves "
                          "passed positionally through checkpoint, so every boundary tensor goes "
                          "through save_for_backward (saved_tensors_hooks, e.g. ActStash) "
                          "instead of being held by the checkpoint frame until backward. "
                          "Structure is rebuilt inside the checkpoint before the wrapped forward "
                          "runs; semantics-preserving (objects aliased across slots share one "
                          "leaf). Covers keyword-only params, **kwargs contents and tensors "
                          "inside containers. Default False keeps the stock PyTorch call shape."},
    )


class ChunkLossPlanConfig(BaseArguments):
    apply_module: str = field(
        default="lm_head",
        metadata={"help": "module that applied chunk loss"}
    )
    chunk_size: Optional[int] = field(
        default=None,
        metadata={"help": "Chunk size. Legacy (impl_type='legacy'): token-chunk size along seq, "
                          "None falls back to 1024. CCE (impl_type='cce'): reused as the outer "
                          "seq_chunk_size, None passes through to the kernel as single segment "
                          "(no seq chunking)."},
    )
    total_chunk_size: int = field(
        default=4096,
        metadata={"help": "Size of total chunk loss"},
    )
    impl_type: Literal["legacy", "cce"] = field(
        default="legacy",
        metadata={"help": "Chunk loss implementation: 'legacy' or 'cce'"},
    )
    vocab_tile_size: Optional[int] = field(
        default=4096,
        metadata={"help": "Vocab tile size for CCE loss"},
    )
    store_logits: bool = field(
        default=False,
        metadata={"help": "Save full logits in the hidden dtype for CCE backward instead of "
                          "recomputing them. Trades N*V*element_size bytes of device memory "
                          "for one fewer N*V*H matmul."},
    )


class LossArguments(BaseArguments):
    loss_type: Optional[str] = field(
        default="raw",
        metadata={"help": "Type of loss function type, If ot provided, will be computed based on raw model loss function"},
    )
    router_aux_loss_coef: float = field(
        default=0.0,
        metadata={"help": "Router Auxiliary Loss Coefficient"},
    )
    router_aux_loss_offload: bool = field(
        default=False,
        metadata={"help": "Whether apply router auxiliary loss offload"},
    )
    router_aux_loss_type: Literal["local", "global"] = field(
        default="local",
        metadata={
            "help": "Router auxiliary loss scope. 'local' uses per-microbatch statistics; "
                    "'global' follows Megatron-LM global_aux_loss semantics by aggregating "
                    "expert token counts across the HSDP group. Global mode requires "
                    "loss_type='per_token_loss'; when recompute is enabled, "
                    "recompute_plan.use_reentrant must be false."
        },
    )
    router_aux_loss_use_attention_mask: bool = field(
        default=False,
        metadata={
            "help": "Whether global router auxiliary loss excludes masked tokens using a 2D "
                    "[batch, sequence] attention mask. When false, every router input row is "
                    "included."
        },
    )

    @model_validator(mode="after")
    def _validate_global_aux_loss(self):
        if (
            self.router_aux_loss_type == "global"
            and self.router_aux_loss_coef > 0.0
            and self.loss_type != "per_token_loss"
        ):
            raise ValueError(
                "Global router aux loss requires loss_type='per_token_loss'."
            )
        return self


class ActivationOffloadPlanConfig(BaseArguments):
    apply_modules: Optional[List[str]] = field(
        default=None,
        metadata={"help": "module that applied activation offload"}
    )
    impl: Literal["legacy", "stash"] = field(
        default="legacy",
        metadata={"help": "Activation offload implementation. 'legacy': per-layer hidden_states "
                          "swap with resize_(0), self-managed stream and prefetch heuristics. "
                          "'stash': saved_tensors_hooks tenant (act stash) on the shared swap "
                          "cache; all physical behavior (capacity, async, prefetch, eviction) is "
                          "governed by swap_plan."}
    )
    quantizer: Optional[QuantizerPlan] = field(
        default=None,
        metadata={"help": "Quantizer applied to ActStash payloads before offload. None preserves "
                          "the original tensor bit-exactly. Registered names: 'int8_pertoken' and "
                          "'fp8_blockwise' (Ascend 950PR&950DT products only, param 'block_size' "
                          "64/128/192/256); unsupported tensors pass through unchanged."},
    )

    @model_validator(mode='before')
    @classmethod
    def _coerce_quantizer(cls, data):
        return _coerce_quantizer_field(data)


class ChunkMbsPlanConfig(BaseArguments):
    apply_modules: List[str] = field(
        default=None,
        metadata={"help": "module that applied chunkmbs"}
    )

    chunk_mbs: int = field(
        default=1,
        metadata={"help": "chunk_mbs, chunked micro batch size"}
    )

    batch_dim: int = field(
        default=0,
        metadata={"help": "chunk_mbs, batchsize dim"}
    )

    chunk_arg_indexs: List[int] = field(
        default=[0],
        metadata={"help": "chunk_mbs, chunk args indexs"}
    )

    chunk_kwarg_names: List[str] = field(
        default=[],
        metadata={"help": "chunk_mbs, chunk kwarg names"}
    )


class EPBalancePlanConfig(BaseArguments):
    max_dup_experts_num: int = field(
        default=2,
        metadata={"help": "max dup experts num"},
    )


class FeatureArguments(BaseArguments):
    swap_plan: SwapPlanConfig = field(default_factory=SwapPlanConfig)

    recompute_plan: RecomputePlanConfig = field(default_factory=RecomputePlanConfig)

    loss_cfg: LossArguments = field(default_factory=LossArguments)

    enable_chunk_loss: bool = field(
        default=False,
        metadata={"help": "Whether apply chunkloss for loss compute"},
    )
    enable_dynamic_chunk_loss: bool = field(
        default=False,
        metadata={"help": "Whether apply dynamic chunkloss for loss compute"},
    )
    chunkloss_plan: ChunkLossPlanConfig = field(default_factory=ChunkLossPlanConfig)

    enable_activation_offload: bool = field(
        default=False,
        metadata={"help": "Whether apply activation offload"}
    )
    activation_offload_plan: ActivationOffloadPlanConfig = field(default_factory=ActivationOffloadPlanConfig)

    enable_chunk_mbs: bool = field(
        default=False,
        metadata={"help": "Whether apply chunk_mbs"}
    )
    chunkmbs_plan: ChunkMbsPlanConfig = field(default_factory=ChunkMbsPlanConfig)

    enable_ep_balance: bool = field(
        default=False,
        metadata={"help": "Whether apply ep balance strategy"}
    )
    ep_balance_plan: EPBalancePlanConfig = field(default_factory=EPBalancePlanConfig)

    skip_moe_pad_tokens: bool = field(
        default=False,
        metadata={"help": "Whether skip moe pad tokens"}
    )

    vision_pos_embed_chunk: int = field(
        default=0,
        metadata={"help": "Vision pos-embed interpolation chunk size (output positions). "
                          ">0: chunked interpolation (bitwise-equal forward/backward, "
                          "~19 GiB -> ~0.5 GiB peak at 1M pack) -- set e.g. 100000 for "
                          "long-sequence packs. 0 (default): stock full-materialization "
                          "path (OOMs at large N)."},
    )

    fa_varlen_chunk_tokens: int = field(
        default=0,
        metadata={"help": "Chunk size (tokens) for sample-aligned chunked FA calls in the "
                          "kv-allgather packed-varlen path. 0 disables (single full-sequence "
                          "call; backward workspace scales with the full gathered Q, "
                          "~7 GiB at 512K tokens). Chunks break at sample boundaries, "
                          "samples are independent -> bitwise-equal results."},
    )

    enable_grad_norm_overlap: bool = field(
        default=False,
        metadata={"help": "Whether to overlap per-tensor grad-norm computation with backward "
                          "(grad norm overlap, FSDP2 only). The manager lifecycle is owned by the "
                          "feature layer. Unsupported setups fall back to the stock serial path "
                          "with a one-time warning (silently on non-FSDP paths); torch versions "
                          "without the patched post_backward keep the feature off."}
    )

    # Field normalization for the chunk loss plan. This is the single authority that
    # owns enable/disable and impl-specific normalization for chunkloss_plan:
    #
    #   * disabled        -> chunk_size / vocab_tile_size = None  (plain loss path)
    #   * enabled legacy  -> chunk_size None falls back to 1024; vocab tile stripped
    #   * enabled cce     -> vocab tile kept; chunk_size None stays None (opaque, kernel)
    @model_validator(mode="after")
    def _normalize_loss_plan(self):
        plan = self.chunkloss_plan
        impl = plan.impl_type

        if impl == "cce" and not self.enable_chunk_loss:
            raise ValueError(
                "chunkloss_plan.impl_type='cce' requires features.enable_chunk_loss=True, "
                "otherwise CCE loss would be silently disabled."
            )

        if not self.enable_chunk_loss:
            # chunk loss disabled: pass None through so loss build takes the plain path
            if plan.chunk_size is not None:
                plan.chunk_size = None
            if plan.vocab_tile_size is not None:
                plan.vocab_tile_size = None
            plan.store_logits = False
            return self

        # enabled: impl-specific normalization
        if impl == "legacy":
            if plan.chunk_size is None:
                plan.chunk_size = 1024
        if impl != "cce":
            # vocab tile and logit retention only apply to cce
            plan.vocab_tile_size = None
            plan.store_logits = False
        return self
