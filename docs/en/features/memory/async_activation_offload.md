# Async Activation Offload

## Applicable Backends

FSDP2 + Mcore

## Background and Challenges

As the parameter scale of large models grows and sequence lengths increase, the demand for memory during training rises sharply. Current optimization strategies for activations and memory primarily rely on recomputation and sequence parallelism techniques. These techniques have the following bottlenecks:

- Recomputation saves memory by discarding activations from the forward pass and recomputing them during the backward pass, introducing substantial redundant computation.
- Although sequence parallelism can reduce memory usage by distributing the computation of a single sequence across multiple devices, frequent cross-device communication may be difficult to hide effectively.

To address the above challenges, the Async Activation Offload strategy can be used.

## Solution

- Memory Optimization: Offload activation tensors from the device side to the host side, significantly reducing peak memory usage.
- Asynchronous Execution: Utilize a multi-stream mechanism to asynchronously perform offload (D2H) and load (H2D), allowing data transfer to be overlapped with computation.
- Prefetching: During the backward pass, use a `prefetch` mechanism to load required tensors in advance, hiding load latency.

## How to Use

This feature organizes tensor lifecycle by block, enabling flexible management of activations across different model blocks. A usage example is as follows:

```python
with async_save_on_cpu(
    h2d_stream=h2d_stream,
    d2h_stream=d2h_stream,
    block_idx=block_idx,
    depth=depth,
    custom_check_fn=your_check_fn
):
    # Forward computation code for a model block, shown here as an example only
    output = layer(input)
```

### Parameter Details

- `h2d_stream`/`d2h_stream`: H2D and D2H streams. It is recommended to create a dedicated global stream for executing H2D and D2H tasks to achieve asynchronization with the computation stream.
- `block_idx`: Index of the current block within a model.
- `depth`: Total number of layers in a model.
- `custom_check_fn`: Custom check function. Only activations for which the check returns True are offloaded. It is recommended to select, according to actual conditions, the parts with heavy computation and a small number of activation parameters, and to combine this with the recomputation strategy: recompute the parts with a large number of activation parameters and short computation time, and offload the parts with a small number of activation parameters and long computation time. Otherwise, the H2D and D2H overhead is too large to be hidden by computation

## Use Cases and Results

- Long-sequence scenarios for multimodal models: The computation load of self-attention grows quadratically with sequence length. This scheme offloads the activations of the self-attention forward computation and skips self-attention recomputation. End-to-end performance gains exceed 20% in typical scenarios.
- FSDP2 scenarios: Under the FSDP2 distributed strategy, model parameters are sharded and aggregated. For shorter sequence lengths, computation time cannot overlap communication overhead. This scheme offloads the activations at recomputation entry points so that memory is freed up and the computation ratio can be increased by enlarging the micro-batch size or the sequence length. End-to-end performance gains exceed 60% in typical scenarios.

> This document describes the self-managed activation offload implementation (legacy path). For the activation offload implementation built on the unified tensor swap foundation (Act Stash), see [Act Stash](act_stash.md); for the foundation feature, see [Swap Core](swap_core.md).
