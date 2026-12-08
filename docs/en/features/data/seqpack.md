# SeqPack

## Background and Challenges

When training multimodal large models, input sequence lengths are highly heterogeneous due to differences in the number of image tokens and the text length. Traditional approaches require padding to the maximum length within a batch, which wastes memory. In addition, traditional approaches do not consider the relationship between the number of tokens across DP groups, and thus easily introduce load imbalance across cards.

## Solution

Concatenate multiple sequences into a length close to `max_seq_len`, and feed the concatenated data to the model as one batch, where the model processes the concatenated data in the TND layout. To ensure that there are enough selectable samples for sequence concatenation, a `buffer` is used to store data; during sequence concatenation, sequence batches that can be concatenated into a length close to `max_seq_len` are popped from the `buffer`. In this way, the total number of tokens on each card is the same, which saves the memory consumed by padding while balancing the data load across cards.

## How to Use

Currently, SeqPack is used via the Megatron-based FSDP2 backend (this path is a transitional solution and will be gradually phased out). Taking the Qwen3 VL model as an example, the following parameters can be set in the `gpt_args` section of its configuration file:

```shell
gpt_args:
    ....
    use_txt_dynamic_batching: true
    max_seq_len: MAX_SEQ_LEN
    dynamic_batch_buffer_size: BUFFER_SIZE
```

Where:

* `use_txt_dynamic_batching`: The switch of SeqPack. Setting it to `true` enables the SeqPack feature. The default value is `false`.
* `max_seq_len`: Length of the concatenated sequence. The default value is `2048`.
* `dynamic_batch_buffer_size`: Buffer size. The default value is `200`.
