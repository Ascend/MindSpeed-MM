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

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Union
import logging
import torch

from mindspeed_mm.fsdp import envs
from mindspeed_mm.fsdp.utils.device import IS_NPU_AVAILABLE, is_arch35
from mindspeed_mm.fsdp.config.arguments.base_args import BaseArguments

logger = logging.getLogger(__name__)


class FSDPPlanConfig(BaseArguments):
    """Configuration for Fully Sharded Data Parallelism (FSDP) plan."""
    ignored_modules: List[str] = field(default_factory=list)
    apply_modules: List[str] = field(default_factory=list)

    # mp_policy settings
    param_dtype: Optional[str] = None
    reduce_dtype: Optional[str] = None
    output_dtype: Optional[str] = None
    cast_forward_inputs: bool = True
    reshard_after_forward: bool = True

    # prefetch settings
    num_to_forward_prefetch: Optional[int] = 0
    num_to_backward_prefetch: Optional[int] = 0

    # pregather settings
    pregather: bool = False

    # fsdp2 hook manager
    hook_modules: Optional[List[str]] = None

    cpu_offload: bool = False


class TPPlanConfig(BaseArguments):
    """Configuration for Tensor Parallelism (TP) plan."""
    colwise_parallel: List[str] = field(default_factory=list)
    rowwise_parallel: List[str] = field(default_factory=list)
    sequence_parallel: List[str] = field(default_factory=list)


class EPPlanConfig(BaseArguments):
    """Configuration for Expert Parallelism (EP) plan for MoE models."""
    apply_modules: List[str] = field(default_factory=list)
    use_npu_fused_ops: bool = True
    dispatcher: Literal["alltoall", "allgather", "mc2", "chunkmoe", "mc2_udma", "megamoe"] = "alltoall"
    apply_efsdp_modules: List[str] = field(default_factory=list)
    _gradient_divide_factor: float = None

    efsdp_shard_dim: Literal[0, 1] = field(
        default=1,
        metadata={"help": "Set to 0 to shard stacked expert weights along the expert axis."},
    )

    moe_chunk_size: int = field(
        default=0,
        metadata={"help": "Chunk size for chunked MoE dispatch; 0 means no chunking (the whole token sequence is one chunk)."}
    )
    moe_num_chunks: int = field(
        default=0,
        metadata={"help": "Fixed number of chunks for chunked MoE dispatch; chunk length is derived as ceil(num_tokens / moe_num_chunks) and tail chunks are padded empty so every EP rank has the same chunk count. 0 means disabled; mutually exclusive with moe_chunk_size."}
    )
    chunk_moe_recompute: bool = field(
        default=False,
        metadata={"help": "Whether to enable Gradient Checkpointing (Activation Recomputation)."}
    )

    def model_post_init(self, __context):
        if self.dispatcher == "megamoe":
            if is_arch35():
                raise ValueError("megamoe dispatcher does not support Ascend 950PR&950DT products")
            if not self.use_npu_fused_ops:
                raise ValueError("megamoe dispatcher requires use_npu_fused_ops=True")
        if self.moe_chunk_size > 0 and self.moe_num_chunks > 0:
            logger.warning(
                "moe_chunk_size (%s) and moe_num_chunks (%s) are both set; "
                "moe_num_chunks takes precedence and moe_chunk_size is ignored.",
                self.moe_chunk_size, self.moe_num_chunks,
            )


class VocabPlanConfig(BaseArguments):
    """Configuration for Vocabulary Parallelism (VP) plan for Ngram embedding tables."""
    apply_modules: List[str] = field(default_factory=list)
    dispatcher: Literal["alltoall"] = field(
        default="alltoall",
        metadata={"help": "Routing backend of the lookup. Only the all-to-all dispatcher exists today; "
                          "the field stays so a plan keeps naming it explicitly."}
    )
    prefetch: bool = field(
        default=True,
        metadata={"help": "Look the table rows up before the layer that consumes them: the n-gram ids "
                          "depend only on input_ids, so the lookup is not repeated by recomputation "
                          "and can overlap with the preceding layers."}
    )
    prefetch_split: bool = field(
        default=False,
        metadata={"help": "Split that prefetch in two: route the ids and start the cpu-to-device copy "
                          "before the decoder layers, then cast and send the rows back inside the layer "
                          "that consumes them. The copy then runs under the layers in between, at the "
                          "cost of one extra embedding all-to-all in the recomputation pass."}
    )
    host_by_cpu: bool = field(
        default=True,
        metadata={"help": "True keeps the n-gram table in host (cpu) memory and ships the touched rows "
                          "per lookup: row-sparse gradient, a cpu-side sparse optimizer, dedup and "
                          "prefetch. False keeps the table on the accelerator, sharded over the "
                          "vocabulary group: dense gradient, the model's own optimizer, and none of the "
                          "cpu-side machinery. The two are numerically equivalent."}
    )
    dedup: bool = field(
        default=True,
        metadata={"help": "Collapse repeated n-gram ids before routing and expand them after the rows "
                          "come back, so both all-to-alls, the cpu fetch and the step-end merge carry "
                          "distinct rows only. The forward output is unchanged. Costs one unique() over "
                          "the lookup ids, which pays off whenever a step repeats an id; turn it off "
                          "for a corpus where almost every id is distinct."}
    )
    async_offload: bool = field(
        default=True,
        metadata={"help": "Move the row transfers between cpu and accelerator onto a side stream so "
                          "they overlap the compute stream. Covers the backward row-gradient copy and, "
                          "with prefetch_split, the forward copy. Off makes every transfer block."}
    )
    device_merge: bool = field(
        default=True,
        metadata={"help": "Merge the step's row gradients on the device instead of gathering them to the "
                          "cpu first. A debugging switch: it changes where the merge runs, not the result."}
    )
    device_sort: bool = field(
        default=False,
        metadata={"help": "Sort the row ids on the device while accumulating; only matters when "
                          "device_merge is off."}
    )

    def model_post_init(self, __context):
        # Two renames landed together, and the base class accepts unknown keys, so a stale plan would
        # otherwise be ignored and silently take the cpu path.
        legacy = {
            "device": "host_by_cpu (true: table on cpu, false: table on the accelerator)",
            "async_transfer": "async_offload",
        }
        stale = [f"{key} -> {hint}" for key, hint in legacy.items() if key in (self.model_extra or {})]
        if stale:
            raise ValueError("[Vocabulary Parallel] stale vocab_plan keys: " + "; ".join(stale))


class RecomputePlanConfig(BaseArguments):
    """Configuration for recompute plan."""
    apply_modules: List[str] = field(default_factory=list)
    use_reentrant: bool = False


class ParallelArguments(BaseArguments):
    data_parallel_size: Optional[int] = field(
        default=None,
        metadata={"help": "Size of data parallelism. If None, calculated automatically."}
    )

    fully_shard_parallel_size: Union[str, int] = field(
        default="auto",
        metadata={"help": "Fully Sharded Data Parallel size. (Sharding parameters)"}
    )

    fsdp_plan: FSDPPlanConfig = field(default_factory=FSDPPlanConfig)

    tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "Tensor Parallel size. (Cols/Rows splitting)"}
    )
    tp_plan: TPPlanConfig = field(default_factory=TPPlanConfig)

    ring_attention_size: int = 1 # Size for Ring Attention
    ulysses_parallel_size: int = 1 # Size for Ulysses parallelism
    # Size of the orthogonal CP group used to all-gather K/V after Ulysses.
    # Total context parallel size is ulysses_parallel_size * kvallgather_parallel_size.
    # Ring attention is intentionally not combined with kvallgather (mutually exclusive).
    kvallgather_parallel_size: int = 1
    expert_parallel_size: int = field(
        default=1,
        metadata={"help": "Expert Parallel size for MoE models."}
    )
    expert_fully_shard_parallel_size: int = field(
        default=None,
        metadata={"help": "FSDP size inside Expert Parallel groups."}
    )
    expert_data_parallel_size: int = field(
        default=1,
        metadata={"help": "Expert Data Parallel size for MoE models."}
    )
    ep_plan: EPPlanConfig = field(default_factory=EPPlanConfig)

    vocab_parallel_size: int = field(
        default=1,
        metadata={"help": "Vocabulary Parallel size. The rows of a large embedding table (e.g. the qwen4_exp PLE ngram_embedding) are split across this many ranks, like EP splits experts."}
    )
    vocab_data_parallel_size: int = field(
        default=1,
        metadata={"help": "Replication size for Vocabulary Parallel shards. Derived as world_size // vocab_parallel_size; it only exists to finish the world."}
    )
    vocab_plan: VocabPlanConfig = field(default_factory=VocabPlanConfig)

    recompute: bool = field(
        default=False,
        metadata={"help": "Whether to enable Gradient Checkpointing (Activation Recomputation)."}
    )
    recompute_plan: RecomputePlanConfig = field(default_factory=RecomputePlanConfig)

    def model_post_init(self, __context):
        self.local_rank = envs.get("LOCAL_RANK", required=True)
        self.global_rank = envs.get("RANK", required=True)
        self.world_size = envs.get("WORLD_SIZE", required=True)

        if self.fully_shard_parallel_size == "auto":
            # If -1, use all remaining processes after tensor parallelism for FSDP
            self.fully_shard_parallel_size = self.world_size // self.tensor_parallel_size
        else:
            self.fully_shard_parallel_size = int(self.fully_shard_parallel_size)

        if self.expert_fully_shard_parallel_size is None:
            self.expert_fully_shard_parallel_size = self.world_size // (self.expert_parallel_size * self.expert_data_parallel_size)

        if (
            self.world_size
            % (
                self.tensor_parallel_size
                * self.ring_attention_size
                * self.ulysses_parallel_size
                * self.kvallgather_parallel_size
            )
            != 0
        ):
            raise ValueError(
                f"World size should be a multiple of tensor_parallel_size: {self.tensor_parallel_size}, "
                f"ulysses_parallel_size: {self.ulysses_parallel_size}, "
                f"kvallgather_parallel_size: {self.kvallgather_parallel_size}, "
                f"ring_attention_size: {self.ring_attention_size}."
            )
        if (
            self.world_size
            % (
                self.tensor_parallel_size
                * self.fully_shard_parallel_size
            )
            != 0
        ):
            raise ValueError(
                f"World size should be a multiple of tensor_parallel_size: {self.tensor_parallel_size}, fully_shard_parallel_size: {self.fully_shard_parallel_size}."
            )

        dp_size = self.world_size // (
            self.tensor_parallel_size
            * self.ring_attention_size
            * self.ulysses_parallel_size
            * self.kvallgather_parallel_size
        )
        if self.data_parallel_size is None:
            self.data_parallel_size = dp_size

        if self.data_parallel_size != dp_size:
            raise ValueError(
                f"data_parallel_size should match world_size / (tp * ulysses * kvallgather * ring): "
                f"tp={self.tensor_parallel_size}, ulysses={self.ulysses_parallel_size}, "
                f"kvallgather={self.kvallgather_parallel_size}, ring={self.ring_attention_size}."
            )

        cp_size = self.ring_attention_size * self.ulysses_parallel_size * self.kvallgather_parallel_size
        if self.fully_shard_parallel_size < cp_size:
            raise ValueError("fully_shard_parallel_size should be >= ring_attention_size * ulysses_parallel_size * kvallgather_parallel_size.")
        if self.fully_shard_parallel_size % cp_size != 0:
            raise ValueError("fully_shard_parallel_size should be divisible by ring_attention_size * ulysses_parallel_size * kvallgather_parallel_size.")
        if self.tensor_parallel_size != 1:
            raise ValueError("Tensor parallel size not supported yet.")
        if self.ring_attention_size != 1 and not IS_NPU_AVAILABLE:
            raise ValueError("Ring Attention only support on NPU.")
        if self.kvallgather_parallel_size != 1 and self.ring_attention_size != 1:
            raise ValueError("KV AllGather does not support Ring Attention; should set ring_attention_size=1.")

        # edp=1 → FSDP；edp>1 → HSDP
        if self.world_size % (self.expert_fully_shard_parallel_size * self.expert_parallel_size * self.expert_data_parallel_size) != 0:
            raise ValueError(
                f"world_size({self.world_size}) must be divisible by "
                f"expert_fully_shard_parallel_size({self.expert_fully_shard_parallel_size}) * "
                f"expert_parallel_size({self.expert_parallel_size}). "
                f"expert_data_parallel_size({self.expert_data_parallel_size}). "
                f"This is required for constructing the EP mesh ('edp', 'efsdp', 'ep')."
            )
        if self.expert_data_parallel_size > 1 and self.expert_fully_shard_parallel_size > 1:
            if self.expert_parallel_size == 1:
                raise ValueError(
                    f"HSDP mode requires expert_parallel_size > 1, "
                    f"got {self.expert_parallel_size}"
                )

        # vp and vdp must cover the world: vdp is derived, it only exists to finish the world
        if self.vocab_parallel_size > 1:
            if self.world_size % self.vocab_parallel_size != 0:
                raise ValueError(
                    f"world_size({self.world_size}) must be divisible by "
                    f"vocab_parallel_size({self.vocab_parallel_size})."
                )
            ##self.vocab_data_parallel_size = self.world_size // self.vocab_parallel_size
            if self.vocab_data_parallel_size != self.world_size // self.vocab_parallel_size:
                logger.warning(
                    f"vocab_data_parallel_size({self.vocab_data_parallel_size}) does not match,switch to auto calculated value"
                )
                self.vocab_data_parallel_size = self.world_size // self.vocab_parallel_size
            if not self.vocab_plan.apply_modules:
                # EP behaves the same way: a size above one with an empty plan simply does nothing, so a
                # debugging configuration stays valid instead of failing at parse time.
                logger.warning(
                    "[Vocabulary Parallel] vocab_parallel_size=%d but vocab_plan.apply_modules is "
                    "empty: vocabulary parallelism will not be applied.", self.vocab_parallel_size,
                )
        elif self.vocab_plan.apply_modules:
            logger.warning(
                "[Vocabulary Parallel] vocab_plan.apply_modules is configured but vocab_parallel_size "
                "== 1: the plan is ignored and the n-gram table stays an ordinary parameter."
            )
