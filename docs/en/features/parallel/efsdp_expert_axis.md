# FSDP2 Expert-Axis Weight Sharding

## Background and Challenges

In native FSDP2 MoE training, expert parallelism (EP) assigns experts to groups. Expert FSDP (E-FSDP) then shards the weights of each group across ranks. For a weight of shape `[experts, matrix rows, matrix columns]`, the default `Shard(1)` splits the matrix rows. Assembling each expert matrix after the forward AllGather and preparing its gradients in the backward pass require layout operations.

## Solution

With `Shard(0)`, each rank stores complete matrices for a consecutive range of experts. This avoids slicing and concatenating rows to reconstruct individual expert matrices. EP continues to route tokens to the same experts.

Consider a MoE layer with 512 routed experts on 128 ranks. EP4 divides these experts into four groups of 128 experts. The figure shows the first group (experts 0 through 127). Global ranks 0, 4, 8, ..., 124 form its 32-rank E-FSDP mesh. Each expert's `gate_up_proj` matrix has 2560 rows and 1280 columns.

![Weight ownership at EP coordinate 0. Rank 0 holds the first 80 rows of every expert with row sharding, or the complete matrices of experts 0 through 3 with expert-axis sharding.](../../../../sources/images/features/fsdp2/expert_axis_sharding.png)

Follow rank 0 across the figure. On the left it stores the first `2560 / 32 = 80` rows of all 128 experts, giving a local shape of `[128, 80, 1280]`. On the right it stores all 2560 rows of experts 0 through 3, giving a local shape of `[4, 2560, 1280]`. Rank 4 stores experts 4 through 7. Both layouts store the same number of parameters per rank.

For HF loading from a complete expert parameter tensor, DTensor computes the starting expert and local expert count from the target parameter layout. In this example rank 1 takes four experts starting at index 128 along dimension 0. Use this option with the full-tensor HF loading path. Expert-group streaming HF loading does not currently support this layout.

## How to Use

When EP and E-FSDP both shard the expert dimension, the full-tensor HF loader identifies the last two mesh axes by position as E-FSDP and EP, in that order. The target parameter mesh is `(efsdp, ep)` or `(edp, efsdp, ep)` with a leading EDP replica axis. Layouts with the last two axes swapped, such as `(edp, ep, efsdp)`, have not been validated.

Add `efsdp_shard_dim` under `parallel.ep_plan` in an existing expert-parallel training YAML file. The relevant fields for the EP4 example are shown below.

```yaml
parallel:
  expert_parallel_size: 4
  ep_plan:
    efsdp_shard_dim: 0
```

| Value | Weight shard axis | Requirements |
| --- | --- | --- |
| `1` (default) | Dimension 1 | Used when the field is omitted |
| `0` | Expert dimension | E-FSDP partitions the experts within each EP group. When an EDP replica axis is present, replicas hold the same local shard. |

The expert count per EP group may be unevenly divisible across E-FSDP ranks. For example, with 508 experts and EP4, each EP group owns 127 experts. Across 32 E-FSDP ranks, the first 31 ranks each own four experts and the last owns three. The HF loader reads the actual offset and size reported by DTensor. Model-specific requirements for EP still apply.
