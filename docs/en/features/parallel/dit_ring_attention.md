# DiT Ring Attention Sequence Parallelism

## Problem Analysis

In multimodal model training, the importance of long-sequence training is gradually becoming evident. In the field of generative AI, such as video generation tasks, long contexts need to be reasoned over at both the spatial and temporal levels. Existing parallel methods such as data, tensor, and pipeline parallelism cannot split along the sequence dimension. As the sequence dimension (S) grows, the training memory overhead increases at a rate of $O$($S^2$). Therefore, specific optimizations for long-sequence scenarios are required to meet the training requirements of long-sequence training scenarios.

## Solution

The Ring Attention long-sequence parallelism scheme is introduced to address the challenge of scaling the sequence dimension.

> [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/pdf/2310.01889)

The Double Ring Attention algorithm is also supported, further accelerating the original Ring Attention implementation.

> [LoongTrain: Efficient Training of Long-Sequence LLMs with Head-Context Parallelism](https://arxiv.org/pdf/2406.18485)

## How to Use

- Use case: When the video resolution/number of frames is set to a large value, a single device cannot complete the DiT computation during training, and DiT-RingAttention needs to be enabled.
- How to enable: modify the following variables in the startup script `pretrain.sh`.

```shell
CP=8

GPT_ARGS="
    --context-parallel-size ${CP} \
    --context-parallel-algo megatron_cp_algo \
    --use-cp-send-recv-overlap \
    --cp-window-size [int] \
    --megatron-cp-in-bnsd \
    --attention-mask-type [str] \
...
"
```

- `--use-cp-send-recv-overlap` is an optional parameter and is recommended to be enabled. Once enabled, the send receive overlap feature is supported
- `--cp-window-size [int]` is an optional parameter that sets the inner window size of the double-layer Ring Attention in the algorithm. Ensure that cp_size is divisible by this parameter
  - The default value is 1, which means the original Ring Attention algorithm is used.
  - A value greater than 1 enables the Double Ring Attention algorithm, optimizing the performance of the original Ring Attention.
- `--megatron-cp-in-bnsd` is an optional parameter and is recommended to be enabled, because the default `fa_layout` is "sbh"; once enabled, computation in the [B, N, S, D] format is supported, which can improve performance
- `--attention-mask-type` sets the type of mask used during attention computation. Optional values are `general` and `causal`, where `general` represents full attention and `causal` represents causal attention.

## Effectiveness

By partitioning the input sequence across multiple compute devices, memory consumption per device is reduced. Compared to not enabling sequence parallelism, per-step time increases; however, computational efficiency improves compared to recomputation.

## Notes

1. Enabling Context Parallelism (CP) requires enabling Flash Attention simultaneously; otherwise, the feature is not supported.
2. At a sequence length of 8k, because the computation time is shortened, the send receive time after CP partitioning becomes longer than the computation time instead, degrading performance. Therefore, it is recommended to configure seq-length/context-parallel-size > 8k for the best effect. For the specific formula, refer to: S/(Talpha) >= 1/(Wbeta), where S=seq-length/context-parallel-size, T is the theoretical computing power of the chip, alpha is the computation efficiency, W is the theoretical communication bandwidth, and beta is the bandwidth utilization.
3. When the inner window (`--cp-window-size`) is increased, the degree of concurrency between communication and computation improves. However, due to potential on-chip memory bandwidth contention, overall efficiency may decrease. Tuning based on the specific deployment scenario is required.
