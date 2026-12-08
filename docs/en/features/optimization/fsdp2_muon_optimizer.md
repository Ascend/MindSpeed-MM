# FSDP2 Muon Optimizer

## Applicable Backends

FSDP2 + Mcore

## Background and Challenges

Muon (Momentum Orthogonalized by Newton-Schulz) is a class of optimizers designed for matrix parameters. It orthogonalizes the update direction of two-dimensional weight matrices and can serve as an optimization choice in addition to AdamW.

The main advantage of Muon is that it leverages the matrix structure of hidden-layer weights in neural networks to impose an orthogonalization constraint on the momentum update direction, making the update direction of two-dimensional weight matrices closer to a well-conditioned spectral norm update. In some public experiments, Muon has demonstrated better sample efficiency and computational efficiency, that is, achieving a comparable loss with less training time or fewer FLOPs. However, the actual benefit still depends on the model architecture, batch size, learning rate, and training stage, and needs to be validated against the specific task.

Public use cases include:

- [Kimi K2](https://github.com/MoonshotAI/Kimi-K2) trains with Muon/MuonClip at the 1T MoE scale.
- [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf) describes the Muon algorithm used to train DeepSeek-V4.
- [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/README.md) is trained with the Muon optimizer, and Muon is recommended for continued training or LoRA fine-tuning.
- [NVIDIA NeMo-RL](https://docs.nvidia.com/nemo/rl/latest/guides/muon-optimizer.html) provides examples of using Muon in the Qwen3-235B-A22B SFT and Qwen2.5-7B DAPO scenarios.

The implementation in this repository partially references the [MoonshotAI/Moonlight example Muon](https://github.com/MoonshotAI/Moonlight/blob/master/examples/toy_train.py) and [KellerJordan/Muon](https://github.com/KellerJordan/Muon/blob/master/muon.py), and adds DTensor sharding support for the FSDP2 backend. The optimizer is implemented in `mindspeed_mm/optimizer/muon/`, and the parameter grouping logic is in `mindspeed_mm/fsdp/optimizer/muon_routing.py`.

## Solution

Under the FSDP2 backend, the Muon optimizer first splits parameter groups into Muon parameters and AdamW fallback parameters:

- Two-dimensional weights use Muon except in the following cases.
- The following parameters use the AdamW fallback:
  - Biases (names ending in `.bias`)
  - Parameters of `nn.Embedding` modules and of modules named `lm_head` or `output_layer`
  - Parameters whose names contain any of the keywords `embedding`, `embed_tokens`, `output_layer`, `lm_head`, or `muon_fallback_param_keywords` (case-insensitive)
  - Two-dimensional weights with at least one dimension of size 1 (orthogonalizing a vector only normalizes it)
  - Non-two-dimensional parameters (except the weights selected by `muon_per_expert`, see below)
- The parameter groups produced by the split retain settings such as the learning rate, weight decay, no-decay grouping, and `lr_scaling_plan`. Set `no_decay_params` or `no_decay_modules` to exclude the specified parameters or module types from weight decay. Both lists are empty by default.

The Muon update process is as follows:

1. Update the momentum buffer with the exponential moving average (EMA) of the gradients, using Nesterov momentum by default.
2. Orthogonalize the update direction with Newton-Schulz (NS) iterations.
   - For matrices whose long side is more than 1.5 times the short side, that use 5 or 10 iterations, and that are computed locally, use FP16 Gram NS. This method iterates on the smaller Gram matrix X·Xᵀ and recomputes the Gram matrix from X at the specified steps to control rounding error.
   - Otherwise, use standard BF16 NS.
   - The normalization norm is computed in FP32.
   - Updates keep BF16 or FP16 computation precision during cross-rank exchanges and similar steps, because converting the result to a higher precision does not add effective precision. When writing updates back to FP32 parameters, FP32 addition is used.
   - On the NPU, when `torch_catlass` provides kernels for the Ascend 950PR&950DT series products, matrices that meet the shape conditions use CATLASS SYRK. Other shapes use PyTorch. When the CATLASS kernel is missing or unsupported, the optimizer emits a warning on the NPU.
3. Apply weight decay, then scale the update based on `lr`, `matched_adamw_rms`, and the matrix shape, and write it back.

### Sharded Parameters

In FSDP2, parameters are sharded as DTensors. Based on a Newton-Schulz cost estimate, Muon assigns each eligible row-sharded two-dimensional weight to a rank that owns the computation (the owner). The owner gathers the full matrix through all-to-all, performs the orthogonalization, and sends the rows for each rank back. The cost estimate accounts for standard NS, Gram NS, Gram recomputation, CATLASS kernel selection, and call overhead. Matrices are exchanged in batches. Communication and computation of different batches can overlap depending on the workload and backend capabilities. Before the exchange, each participating process group performs one all-reduce to check that the parameter identity, shape, gradient presence, and scheduling settings are consistent across ranks, and to validate the local row layout. This check requires the parameter groups and grid membership to be identical across ranks.

Per-head and per-expert updates can perform independent owner exchanges per head block or expert block. Per-head column shards that meet the distributed Gram NS conditions stay sharded. Each rank computes an FP32 local Gram matrix, and the results are summed in FP32. Unsupported layouts fall back to DTensor redistribution.

The whole-matrix owner exchange supports the following environment variables:

- `MINDSPEED_MM_MUON_OWNER_WAVE_BYTES`: maximum number of bytes of full matrices that a single owner gathers in one batch. The default is 1 GiB. A single matrix exceeding this value occupies a batch by itself.
- `MINDSPEED_MM_MUON_OWNER_MAX_INFLIGHT`: limits the number of concurrent gather windows and the number of results pending send-back separately. Both default to 2.
- `MINDSPEED_MM_MUON_OWNER_SCATTER_COMM`: when the owner process group covers all ranks, set this to `1` to send results back using a separate process group. The default is `0`.

The batch budget counts only the gathered input matrices, while total optimizer memory also involves other overhead. Exchange buffers, retained updates, stacked owner batches, and Newton-Schulz workspaces also occupy memory. Increasing the number of batches processed concurrently may increase memory usage, while the optimizer latency does not necessarily decrease. When evaluating communication overlap and owner load, record under identical settings the time of the gather, NS, and send-back stages, the waiting time not hidden by overlap, the total optimizer time, the peak memory, and the owner computation time on each rank.

### Shard Layouts and Execution Paths

The `d` in `Shard(d)` denotes the **tensor** dimension, and the device mesh dimension specifies the ranks that share this shard. The tensor shape of per-expert weights is `[experts, rows, columns]`.

| Parameter Layout | Execution Path | Configuration Notes |
| --- | --- | --- |
| Whole two-dimensional matrix, one regular `Shard(0)`, other mesh dimensions replicated | Owner all-to-all when the local gradient rows on each rank match the expected row range | Contiguous row sharding is used, and the mesh dimension name is arbitrary. |
| Per-head, one regular `Shard(0)`, all shard boundaries falling between heads | Local NS on complete heads | The condition holds when the number of FSDP shards divides the number of heads. Uneven or empty shards are also accepted as long as no boundary splits a head. |
| Per-head, one regular `Shard(1)`, head shape and iteration count meeting the conditions | Distributed Gram NS, summing local Gram matrices in FP32 | A single head must satisfy `columns > 1.5 * head_rows`, and the iteration count must be 5 or 10. |
| Per-head, other supported cases with one regular `Shard(0)` or `Shard(1)` | Per-head owner all-to-all | Row shards may split heads, and column shards that do not meet the distributed Gram conditions also take this path. |
| Per-expert, optional `Shard(0)` on the mesh dimension named `ep` and one regular `Shard(1)` on another mesh dimension | Per-expert owner all-to-all within the row shard group | EP keeps different experts independent, and eFSDP shards the rows of each expert matrix. This layout still requires communication for row-sharded experts. |
| Other layouts, including multiple sharding dimensions involved in the split and unsupported eHSDP layouts | Fall back to all-gather or redistribution | The fast path does not accept `Partial` placements or `Shard` subclasses. The fallback requires DTensor to support the target redistribution. |

The per-expert implementation identifies the expert shard through the mesh dimension name `ep`. Renaming or omitting the name may cause the expert dimension to be gathered as well. During fallback, the identified EP expert dimension stays sharded and the matrix dimensions are replicated. Per-head shards on a single rank are computed locally.

### Per-Head and Per-Expert Muon

Model modules declare layouts through `register_muon_layout` in `mindspeed_mm/fsdp/optimizer/muon_metadata.py`. Register parameters on the module that directly holds them. After `muon_per_head` or `muon_per_expert` is enabled, the FSDP2 optimizer reads these declarations. Each enabled mode requires at least one layout declaration for a trainable parameter that meets the conditions. Other eligible matrices continue to use Muon as whole matrices.

Kimi K3 modules declare the following update blocks at construction time, and Kimi K3.1 Pro also uses these update blocks when it reuses the corresponding modules.

- The Q, K, and V of Delta Attention are separate projections, and each projection is split along the row direction into contiguous head blocks of equal size.
- MLA splits the query projection (`q_proj` or `q_b_proj`) and `kv_b_proj` by head. The K and V rows of each head in `kv_b_proj` are treated as one block.
- Both `gate_up_proj` and `down_proj` of routed experts are updated per expert. The gate and up of each expert remain merged in the same matrix of `gate_up_proj`.

### QK-Clip

QK-Clip rescales the attention weights when the observed logits exceed the threshold. After `qk_clip_threshold` is set, Kimi MLA records the maximum pre-softmax logit of each head during training. After the optimizer update, for heads whose maximum exceeds the threshold, set `gamma = qk_clip_threshold/max_logit` and apply the following scaling:

- Multiply the query content weights by `gamma ** qk_clip_alpha`.
- Multiply the key content weights by `gamma ** (1 - qk_clip_alpha)`.
- Multiply the rotary position embedding weights of the query by `gamma`.

Under Ulysses or KV all-gather context parallelism, each rank records the metrics of the heads it is responsible for in a vector covering all heads. The metrics are then reduced to their maximum across ranks within the device mesh of the query weights. QK-Clip requires `optimizer: muon`, `muon_per_head`, and a model hook that binds the query and key weights and provides the metrics. The eager path and the NPU Flash Attention path of Kimi MLA provide these metrics. The DSA Ascend C sparse attention path of Kimi K3.1 Pro lacks these metrics.

In Ulysses, the local heads occupy a contiguous interval of the vector, and the remaining heads are filled with `-inf`. Padding in packed sequences is excluded before the reduction. The device mesh of the query weights must cover all ranks that participate in computing query tokens and heads to obtain the global maximum of each head. The code already implements metric placement and reduction, and various Ulysses, ring, packed sequence, and activation recomputation configurations still need end-to-end model validation. Even when clipping is disabled, the maximum and sum auxiliary data required by attention backward must be retained.

### Update Semantics and Numerical Differences

| Change | Impact |
| --- | --- |
| Gathered, computed, and sent back by the owner under the same coefficients, steps, and chunking settings | Changes where NS is executed. The data exchange preserves tensor values, but the rounding of batched kernels may still differ. |
| Gram rewriting, symmetric half-matrix products, and fused polynomials | Equivalent in exact arithmetic; FP16/BF16 and the operation order introduce finite-precision differences. |
| Coefficient sequence or iteration count | Changes the finite-step update algorithm. The default is still Polar Express, while the early implementation used a single set of Keller coefficients. Explicitly select `ns_coefficients: keller` to compare against the old coefficients. |
| Per-head or per-expert orthogonalization | Changes the matrix blocks solved independently, and therefore also changes the update direction. |
| QK-Clip | Scales the Q/K weights after the optimizer update based on the logits observed during training. If metric or configuration validation fails, the weights and the saved optimizer state keep their original values. |

The momentum buffer changes from a running cumulative sum to an EMA. With identical gradients and momentum coefficients, the EMA equals the original cumulative sum multiplied by `1 - momentum` in exact arithmetic. This positive proportional scaling preserves the direction before the epsilon of the normalization is added. The epsilon and floating-point rounding affect the final update. When validating long-term training accuracy, compare the loss under the same coefficients, steps, layouts, and kernel settings.

### Numerical Rules and Validation Scope

| Rule | Rationale and Validation Scope |
| --- | --- |
| Gram polynomial rewriting and symmetric products | Iterating on `X X^T` allows multiple polynomial factors of the same Gram matrix to be combined and then applied to `X`. These factors commute in exact arithmetic. Numerical checks are still required under finite precision. |
| `long_side > 1.5 * short_side` | This is a dispatch rule chosen based on the cost of rectangular versus square matrix products. The actual performance crossover varies with hardware. |
| Gram recomputation and the 5/10-step restriction | The recomputation points earlier than the last step are selected from `[2, 5, 7]`. With 5 steps, recomputation happens after step 2. With 10 steps, recomputation happens after steps 2, 5, and 7. Plain GEMM and symmetry-preserving SYRK need to be calibrated separately. |
| CATLASS row thresholds 32/256/512, batch size threshold 32, and column thresholds 8192/16384 | The cost model can estimate when computing only one triangular region is faster, while the specific thresholds are based on benchmarks of a single CATLASS build, and other builds may require different values. The polynomial path also requires the row count to be divisible by 32 and the Gram tensor to be contiguous. |

Threshold tests should report the exact code commit, the NPU model, and the versions of CANN, PyTorch, `torch_npu`, and `torch_catlass`, as well as the shapes, data types, coefficients, iteration counts, warm-up iterations, repetitions, and timing method. Re-measure on the target deployment build before judging whether these thresholds are appropriate. Historical calibration and analysis results are not sufficient to establish long-term training accuracy on new source code or training baselines.

Product orientation in the ten-step path: Newton-Schulz uses two kinds of products. `gram_product` computes `X @ X^T` of a rectangular matrix, where the transpose is part of the Gram matrix definition. `symmetric_product` computes the product of two square matrices that are symmetric in exact arithmetic. For this product, `A @ B^T` is equivalent to `A @ B` in exact arithmetic, but the transpose amplifies the antisymmetric rounding error `A @ (B^T - B)`, which accumulates over iterations.

The PyTorch kernel computes the symmetric product using `A @ B`. CATLASS SYRK uses `A @ B^T`, and its polynomial path keeps the operands strictly symmetric by mirroring the lower triangle. The two paths compute different finite-precision forms of the same exact product.

### Megatron Adaptation

The Megatron optimizer adapter constructs the same `Muon` class for regular parameter groups. It can therefore reuse the coefficient sequences, local NS, and CATLASS helper functions. The FSDP2 owner exchange and the per-head and per-expert routing depend on DTensor layouts and the FSDP model construction flow, so Megatron TP sharding requires separate adaptation.

The adaptation must determine the global matrix shape and the sharding direction, provide global normalization and process groups, reproduce the block routing, and map the optimizer and checkpoint state. Distributed Gram requires each local column slice to contain the complete set of rows. Normalization uses the FP32 sum of the local squared norms across ranks, and the local Gram matrices are also summed in FP32 at the start of each segment. QK-Clip additionally needs to gather the global attention maximum across heads and tokens and to bind the corresponding query and key weights. TP and CP combinations need to be validated separately.

## Usage

### FSDP2 Backend

To enable it, set `optimizer` to `muon` in the `training` section of the FSDP2 YAML configuration, and append the other Muon parameters (`matched_adamw_rms`, `muon_momentum`, `ns_steps`) as needed.

```yaml
training:
  lr: 1.0e-5
  weight_decay: 0
  optimizer: muon        # Default value is adamw
  matched_adamw_rms: 0.2
  muon_momentum: 0.95
  ns_steps: 5
  ns_coefficients: polar_express
```

Kimi K3 can enable per-head Muon, per-expert Muon, and QK-Clip.

```yaml
training:
  optimizer: muon
  muon_per_head: true
  muon_per_expert: true
  qk_clip_threshold: 100.0
  qk_clip_alpha: 0.5
```

#### Parameter Description

| Parameter | Type | Default Value | Description |
| --- | --- | --- | --- |
| `training.optimizer` | string | `adamw` | Optimizer type. Valid values are `adamw`, `adamw_swap`, and `muon`. |
| `training.matched_adamw_rms` | float | `0.2` | Controls how closely the magnitude of the Muon update matches the RMS of the AdamW update. |
| `training.muon_momentum` | float | `0.95` | Momentum coefficient of the SGD momentum inside Muon. |
| `training.ns_steps` | int | `5` | Number of Newton-Schulz orthogonalization iterations. A larger number makes the orthogonalization more thorough, but the overhead also increases. |
| `training.muon_fallback_param_keywords` | list[str] | `null` | Additional parameter name keywords that trigger the AdamW fallback beyond the built-in rules. |
| `training.lr` | float | `5e-5` | Base learning rate. For Muon parameters, the update magnitude is adjusted on top of the base learning rate based on `matched_adamw_rms` and the matrix shape. |
| `training.weight_decay` | float | `0.0` | Weight decay coefficient. |

#### Other FSDP2 Parameters

- `ns_coefficients`
  - Description: Newton-Schulz coefficient sequence, using one set of `(a, b, c)` per iteration. If the iteration count exceeds the sequence length, the last set is reused.
  - Valid values:
    - `polar_express` (default): the five-step sequence from the [Polar Express paper](https://arxiv.org/abs/2505.16932).
    - `keller`: Keller Jordan's original single set of coefficients `(3.4445, -4.7750, 2.0315)`.
    - `you`: Jiacheng You's [five-step sequence](https://x.com/YouJiacheng/status/1905861218138804534).

- `muon_per_head`
  - Description: orthogonalize the weight block of each head independently according to the per-head layout declared by the model.
  - Default value: `false`

- `muon_per_expert`
  - Description: orthogonalize each expert matrix independently according to the per-expert layout declared by the model.
  - Default value: `false`

- `qk_clip_threshold`
  - Description: finite non-negative threshold for the maximum attention logit of each head. Requires `muon_per_head` and a compatible metric provider.
  - Default value: `null` (disabled)

- `qk_clip_alpha`
  - Description: value in the range `[0, 1]` that distributes the QK-Clip scaling between the query (`gamma ** alpha`) and the key (`gamma ** (1 - alpha)`).
  - Default value: `0.5`

### Mcore Backend

Enable it with `--optimizer muon`, and set `"muon_optimizer": true` in the `patch` section of `model.json`. Mcore Muon cannot be used together with `--use-distributed-optimizer`. The FSDP2 parameter routing rules above apply only to FSDP2.

#### Parameter Description

| Parameter | Type | Default Value | Description |
| --- | --- | --- | --- |
| `muon_optimizer` (`patch` section in `model.json`) | bool | `false` | Wiring switch for enabling Muon on the Mcore side. |
| `--matched-adamw-rms` | float | `0.2` | Same meaning as `matched_adamw_rms` on the FSDP2 side. |
| `--muon-momentum` | float | `0.95` | Same meaning as `muon_momentum` on the FSDP2 side. |
| `--ns-steps` | int | `5` | Same meaning as `ns_steps` on the FSDP2 side. |

#### Example Script

Start from `examples/wan2.2/5B/t2v/pretrain.sh`. Set the Muon optimizer parameters, and enable `muon_optimizer` in `examples/wan2.2/5B/t2v/pretrain_model.json`.

## Notes

1. In FSDP2, eligible two-dimensional matrices use Muon. Per-expert layout declarations also select three-dimensional expert weights. Other parameter groups in the Muon optimizer use the AdamW fallback.
2. As described above, FSDP2 exchanges shards between ranks to compute the orthogonalized update. The owner batch budget limits only the size of the gathered inputs, and peak memory also includes other overhead.
3. `ns_steps` can be adjusted based on training stability and performance requirements. A smaller step count can be used for quick validation, and for formal training it is recommended to evaluate the effect of the step count together with the loss curve and throughput.
4. `matched_adamw_rms` affects the magnitude of the Muon update. When changing the learning rate, it is recommended to also observe how this parameter affects convergence.
5. When loading a supported old Muon checkpoint, multiply `muon_buffer` by `1 - momentum` using the saved momentum coefficient to convert it to `momentum_buffer`. If both keys exist, the current buffer takes precedence. The FSDP2 distributed checkpoint reads the old fields through the Muon hook and fills in the defaults of the known new parameter group fields. Strict loading still requires the mandatory fields such as the learning rate. CPU tests cover checkpoint save-then-load and the next optimizer update for plain Muon and the flattened MultiOptimizer. Resuming multi-rank EP training still needs validation.
6. QK-Clip validates the metrics and configuration before updating the parameters. If the metrics are missing or invalid, the forward computation may need to be executed again. Valid metrics are cached before the threshold and alpha are validated, so after fixing the relevant configuration, a retry may not need to execute the forward computation again. Parameter groups with a zero learning rate skip clipping and retain the recorded metrics for the next update. All ranks in distributed training must use the same clipping settings.
7. In NPU Flash Attention, QK-Clip uses a `[batch, seq]` padding mask that the kernel does not receive, to exclude padded query rows when computing the per-head maximum. This applies to right-padded batches, tail-padded packed batches (including chunked packed attention), and cached queries. The supported padding paths pass only the causal mask and no key padding mask, so Kimi training with QK-Clip enabled rejects left padding and interior padding. Packed statistics are reduced in head order within each sequence. With ring or local-query KV all-gather context parallelism, batches with padding raise an error. A square padding mask can be used for metric computation, but the existing kernel mask dispatch still does not support `batch == seq`.
