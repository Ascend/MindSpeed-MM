# DDP

## Background and Challenges

FSDP2 shards parameters along dimension 0 (see [FSDP2](fsdp2.md)), which delivers the lowest memory footprint, but sharding itself comes at a cost.

- The forward pass requires all-gather and the backward pass requires reduce-scatter, so on small models or small clusters, communication accounts for a high proportion of the time.
- Parameters exist as sharded DTensors, `state_dict` differs from that of a single-device model, and the weight loading and conversion pipeline is more complex.
- For single-node validation, small-model debugging, or layer-reduced joint debugging, the sharding gains of FSDP2 are limited and only add tuning cost.

## Solution

MindSpeed MM provides a built-in DDP path in the FSDP2 training backend. When `parallel.fully_shard_parallel_size` is 1, the framework no longer runs `fully_shard` on non-expert modules, and instead replicates parameters with PyTorch's composable DDP (`torch.distributed._composable.replicate`).

- It does not change the parameter dtype or replace the forward pass, and the model's external API is the same as that of a single-device model.
- It does not introduce `FlatParameter`, the keys of `state_dict` are exactly the same as those of a single-device model, and weight saving/loading reuses the DCP/HF pipeline of FSDP2.
- MoE models can be combined with expert parallelism: expert parameters are split by `ep_plan` according to EP, and can optionally be FSDP-sharded within the EP group (EFSDP) through `expert_fully_shard_parallel_size`, while non-expert parameters are replicated by DDP; nested expert FSDP units do not enter the DDP reducer, and their gradients are synchronized by FSDP2/EFSDP.
- Gradient reduction is deferred to the last micro-batch of gradient accumulation and then performed as all-reduce, avoiding communication in every micro-batch; nested expert FSDP units stay synchronized through `set_is_last_backward`/`set_requires_all_reduce`.
- No reducer is built when the data parallel group size is 1 (a single device).

## How to Use

DDP and FSDP2 share the training entry point `mindspeed_mm/fsdp/train/trainer.py` and the same six-section YAML configuration, and no additional command-line switch is needed; just set `parallel.fully_shard_parallel_size` to `1`.

```yaml
parallel:
  # Set to 1 to disable FSDP sharding of non-expert parameters and use DDP replication
  fully_shard_parallel_size: 1

  fsdp_plan:
    # Keep this empty under DDP: all non-expert parameters are handled by DDP as a whole
    apply_modules: []
    # DDP does not support CPU offload of parameters, gradients, or optimizer states
    cpu_offload: false
```

Apart from `parallel`, all other configuration sections (`model`, `data`, `features`, `training`, `tools`) are exactly the same as for FSDP2. DDP introduces no additional configuration items; just fill in the model, dataset, and training hyperparameters for your task, and see [FSDP2](fsdp2.md) for the meaning of each field. The launch method is also the same (`export NON_MEGATRON=true`), then start `mindspeed_mm/fsdp/train/trainer.py` with torchrun.

### MoE Models: Combined with Expert Parallelism

For MoE models, expert parameters can use EP on top of DDP, while non-expert parameters are still replicated by DDP. Append the following to the `parallel` section above:

```yaml
parallel:
  fsdp_plan:
    # Required when recomputation is enabled for expert FSDP units; fill in according to the actual model
    hook_modules:
      - model.layers.{*}
    # Optional: mixed precision on the expert side, applied only to expert FSDP units
    param_dtype: bf16
    reduce_dtype: fp32

  # Fill in according to the actual deployment; the product of the three must divide the world size
  expert_parallel_size: 8
  expert_fully_shard_parallel_size: 1
  expert_data_parallel_size: 1

  ep_plan:
    # Fill in the actual expert module paths of the model
    apply_modules:
      - model.layers.{*}.mlp.experts
    apply_efsdp_modules:
      - model.layers.{*}.mlp.experts
    dispatcher: alltoall
    use_npu_fused_ops: true
```

Expert modules only need to be declared in `ep_plan.apply_modules`. Do not list them in `fsdp_plan.apply_modules`.

### Parameter Description

| Parameter | Description |
| --- | --- |
| `parallel.fully_shard_parallel_size` | DDP is enabled when it is set to `1`. FSDP2 parameter sharding is used when it is greater than `1`. |
| `parallel.fsdp_plan.apply_modules` | Must remain an empty list, so that non-expert parameters do not participate in FSDP sharding; expert sharding is specified separately by `ep_plan.apply_efsdp_modules`. |
| `parallel.fsdp_plan.hook_modules` | Hook modules required for recomputation of expert FSDP units; not needed for non-MoE models. |
| `parallel.fsdp_plan.param_dtype`/`reduce_dtype` | Apply only to expert FSDP units. DDP parameters keep `model.dtype`, and no FP32 master parameters are created. |
| `parallel.fsdp_plan.cpu_offload` | Must be `false`. DDP does not support CPU offload of parameters, gradients, or optimizer states. |
| `parallel.expert_parallel_size` and `ep_plan` | Used only by MoE models: expert parameters use EP (optionally EFSDP) and take effect in combination with DDP. |

### Differences from FSDP2

| Dimension | DDP | FSDP2 |
| --- | --- | --- |
| Parameter sharding | Non-expert parameters are not sharded; expert parameters are split by EP. | Sharded into DTensors along dimension 0 according to `fsdp_plan`. |
| Memory footprint | Higher (non-expert parameters, gradients, and optimizer states are kept in full) | Low (amortized across the sharding group) |
| Communication | Backward all-reduce, once per round during gradient accumulation | Forward all-gather, backward reduce-scatter |
| `state_dict` | The same as that of a single-device model. | Sharded DTensors |
| Applicable scenarios | Small models, layer-reduced debugging, single-node validation | Formal training of large models |

## Results

For small models or layer-reduced debugging, DDP eliminates the all-gather/reduce-scatter of FSDP2, so the communication overhead and configuration complexity are lower, and the weights directly match those of a single-device model, which facilitates fast convergence validation. Because non-expert parameters are not sharded, the model size that a single device can hold is significantly smaller than with FSDP2.

## Notes

1. **DDP does not shard non-expert parameters, so the model easily runs out of memory.** Every device must hold the complete non-expert parameters, gradients, and optimizer states, so the memory footprint is significantly higher than that of FSDP2. Training runs out of memory when the model size exceeds the capacity of a single device; in this case, reduce layers: decrease the model configuration (for example, `num_hidden_layers` in the HuggingFace `config.json`) before initializing/loading the weights. You can also enable recomputation (`features.recompute`) and activation offload (`features.enable_activation_offload`), and lower `training.micro_batch_size`, `data.dataset_param.basic_parameters.cutoff_len`, and so on to further compress memory. If the memory requirement still cannot be met after reducing layers, switch back to FSDP2 (`fully_shard_parallel_size > 1`) so that parameters participate in sharding.
2. Once DDP is enabled, `fsdp_plan.apply_modules` no longer takes effect; keep it empty, and do not mix FSDP2 sharding units with DDP.
3. DDP does not support `fsdp_plan.cpu_offload: true`; the configuration raises an error immediately.
4. DDP does not support vocabulary parallelism (`vocab_parallel_size > 1`).
5. Mixed-precision configurations such as `param_dtype` and `reduce_dtype` apply only to expert FSDP units; the precision of DDP parameters is determined by `model.dtype`, and the framework does not create FP32 master parameters for them.
6. DDP weight saving/loading reuses the DCP/HF pipeline of FSDP2, and the `state_dict` keys are the same as those of a single-device model, so the model code requires no extra adaptation for DDP.
7. MoE models can be combined with EP: non-expert parameters are replicated by DDP, and expert parameters are split by `ep_plan` according to EP (when `expert_fully_shard_parallel_size > 1`, FSDP sharding is further performed within the EP group). In this case, `expert_parallel_size × expert_fully_shard_parallel_size × expert_data_parallel_size` must divide the world size, and expert modules are declared only in `ep_plan.apply_modules`.
