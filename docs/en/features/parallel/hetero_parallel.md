# Hetero Parallel

## Technical Background

In the current mainstream Megatron-based training paradigm (mainly DP/PP/TP, supplemented by SP/CP/EP), which is applicable to homogeneous models such as LLMs (there is only one model, the model structure is laid out in a regular manner, and every layer or every few layers can be regarded as a repeated basic unit), heterogeneous models such as multimodal large models (MLLM, Omni) generally consist of multiple modality encoders, a backbone network, and a decoder, and their model structures differ greatly. When Megatron-LM is used to train a multimodal model, the MLLM is treated as a whole, and the Encoder, LLM, and Generator use the same distributed strategies such as DP and TP; the Encoder and Generator are integrated into the backbone LLM as additional PP stages, which leads to two problems: **model heterogeneity and data heterogeneity**.

- Model Heterogeneity: Different encoders (vision/audio) and the backbone (LLM) have varying computational loads and model sizes, leading to memory and computation imbalances that cause computational bubbles. This specifically manifests as `LLM bound` and `encoder bound` phenomena.
- Data Heterogeneity: The number of tokens for different modalities (text, speech, vision) in training samples varies greatly and changes dynamically (e.g., dynamic resolution). This leads to variations in the computational load across different encoders and the backbone, causing load imbalance. Specific issues include `intra-microbatch` and `inter-microbatch` imbalance.

To address model heterogeneity and data heterogeneity, MindSpeed MM has designed hetero-parallel and an [online data rearrangement scheme](../memory/online_data_rearrange.md), respectively.

## hetero-parallel

### Solution Introduction

`hetero-parallel` (heterogeneous parallelism) decouples the parallel configuration of multimodal models, allowing each submodule to independently configure its own parallelism strategies, thereby resolving the imbalance between computation and storage. Unlike the `dist-train` approach, `hetero-parallel` employs a hybrid deployment of encoders and the backbone network, eliminating the computation bubbles and resource waste caused by independent deployment.

A brief description of the implementation is as follows:

- Online `parallel_state` converter: by storing snapshots of the runtime configurations of different submodules, it dynamically modifies the mpu state of the currently running module at runtime, thereby implementing dynamic conversion of parallel configurations.
- Data dispatch util: the data flow dispatch module for encoder-->LLM, which ensures the correctness of the data flow; communication masking is still under implementation.
- Model hook: mounts hooks before and after the model fw and bw to convert the data flow of different modules and switch the mpu state.
- Heterogeneous PP: implements the `forward_backward_func_list` scheduling of heterogeneous PP.

Two recommended usage scenarios are:

#### Heterogeneous DP/TP/CP

According to the current model workloads (the QwenVL series, etc.), encoders are usually small in scale with low static memory overhead, while the LLM part is large with high static overhead. For this scenario, the encoder can enable DP/CP and the LLM can enable DP/TP/CP. For example, in a short-sequence scenario of the Qwen2.5Omni 7B model, configuring ViT and Audio as DP8 and the LLM as TP4DP2 achieves the best performance.

#### Heterogeneous PP

For scenarios that require PP parallelism (small mbs with large gas, and a large number of LLM parameters), heterogeneous PP can be used, where the ViT and Audio encoders use a large DP and the LLM enables PP. Encoders and the LLM are allowed to use different mbs values, and it is recommended that encoders use a larger mbs (encoder mbs ~= 4-8 LLM mbs) to achieve better performance.

### How to Use

1. Add the following parameters to the training startup script:

    ```shell
    GPT_ARGS="
        ...
        --hetero-parallel \
        --hetero-encoder-mbs-scale {num} \   # Adjust the MBS of the image/audio encoder to be num times that of the text decoder to improve computational efficiency
    "
    ```

2. Add parameters such as `tp/pp/cp` and `mbs` to the submodules that require heterogeneous parallelism in the corresponding `model.json`. Note that the backbone network no longer supports initializing the parallel strategy through the shell script, and all parallel strategies in the shell script must be set to `1`.

    ```txt
    {
       ...
        "image_encoder": {
            "vision_encoder": {
                ...
                "tp":1,
                "pp":1,
                "cp":1
           }
        },
       "audio_encoder": {
            ...
            "tp":1,
            "pp":1,
            "cp":1
        },
        "text_decoder": {
            ...
            "tp":1,
            "pp":1,
            "cp":1
        },
       ...
    }
    ```

    ```shell
    TP=1
    PP=1
    CP=1
    ```

### Scope of Application

Currently, only models trained with `pretrain_vlm` using the Megatron backend, instead of the FSDP2 backend, support this feature.
