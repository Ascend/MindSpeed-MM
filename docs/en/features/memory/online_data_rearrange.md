# Online Data Rearrange

## Technical Background

A training sample of a multimodal large model is a sequence formed by interleaving multimodal tokens such as text, images, and audio. The number of tokens of samples in different modalities varies greatly and changes dynamically (dynamic resolution), which leads to differences in the computation of different encoders and backbone networks and causes load imbalance. Specifically, there are `intra-microbatch` (inter-DP) and `inter-microbatch` (intra-DP) imbalances.

To address the data heterogeneity problem, MindSpeed MM designs a packing + online data rearrangement solution.

## Packing + Online Data Rearrangement

### Solution Introduction

- Objective: balanced computation across LLM DPs (computation is defined as the sum of `sub_seq ** 2`)
- Condition: perform sequence packing and concatenation subject to the maximum sequence length `max_seq_len`

The implementation process is as follows:

1. The dataset assembles data according to the condition and objective.
2. After the dataloader reads the data, the data indices are rearranged for load balancing across encoder DPs.
3. The data is rearranged according to the index positions using all_to_all communication.
4. The encoder performs load-balanced computation.
5. all_to_all communication is performed according to the original indices, so that the embed data is rearranged for LLM load balancing.
6. The LLM performs load-balanced computation.

### How to Use

1. Add the `--use-data-balance` parameter to the training startup script to enable online data load balancing.

```shell
GPT_ARGS="
    ...
    --use-data-balance \
"
```

Note: Currently, only ViT load balancing is supported.
