# Wan2.2 User Guide

- [Wan2.2 User Guide](#wan22-user-guide)
  - [Version Notes](#version-notes)
    - [Reference Implementation](#reference-implementation)
    - [Change Log](#change-log)
  - [Task Support List](#task-support-list)
  - [Environment Installation](#environment-installation)
    - [Repository Cloning](#repository-cloning)
    - [Environment Setup](#environment-setup)
    - [Decord Setup](#decord-setup)
  - [Weight Download and Conversion](#weight-download-and-conversion)
    - [Diffusers Weight Download](#diffusers-weight-download)
    - [Weight Conversion](#weight-conversion)
  - [Pre-Training](#pre-training)
    - [Data Preprocessing](#data-preprocessing)
    - [Training](#training)
      - [Preparations](#preparations)
      - [Parameter Configuration](#parameter-configuration)
      - [Starting Training](#starting-training)
    - [LoRA Fine-Tuning](#lora-fine-tuning)
      - [Preparations](#preparations-1)
      - [Parameter Configuration](#parameter-configuration-1)
      - [Starting Fine-Tuning](#starting-fine-tuning)
  - [Inference](#inference)
    - [Preparations](#preparations-2)
    - [Parameter Configuration](#parameter-configuration-2)
    - [Starting Inference](#starting-inference)
  - [Environment Variable Declaration](#environment-variable-declaration)

## Version Notes

### Reference Implementation

[Pre-training]

5B:

```shell
url=https://github.com/modelscope/DiffSynth-Studio.git
commit_id=f0ea049
```

A14B:

```shell
url=https://github.com/modelscope/DiffSynth-Studio.git
commit_id=833ba1e
```

[Inference]

```shell
url=https://github.com/huggingface/diffusers/tree/v0.35.1
```

### Change Log

2025.10.11: First support for the Wan2.2 model

## Task Support List

| Model Size | Task Type | Pre-Training | Online T2V Inference | Online I2V Inference |
|------|:----:|:----|:-----|:-----|
| 5B | t2v  | ✔ | ✔ |  |
| 5B | ti2v  | ✔ |  | ✔ |
| A14B  | t2v  | ✔ | ✔ |  |
| A14B  | i2v  | ✔ |  | ✔ |

## Environment Installation

[It is recommended to use the matching environment version during model development.]

Please refer to the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/en/guides/installation/install_guide.md).

### Repository Cloning

Clone the MindSpeed MM repository and go to the repository root directory:

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
```

### Environment Setup

Run the following command:

```bash
bash scripts/install.sh --megatron --msid 96bc0a3bf3398bf45ac26e0bded95ee174ac449b
```

### Decord Setup

[X86 Installation]

```bash
pip install decord==0.6.0
```

[Arm Installation]

For installation via `apt`, see the [decord repository](https://github.com/dmlc/decord).

For installation via `yum`, see the [build script](https://github.com/dmlc/decord/blob/master/tools/build_manylinux2010.sh).

---

## Weight Download and Conversion

### Diffusers Weight Download

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

|   Model   |   Hugging Face Download Link   |
| ---- | ---- |
|   5B   |   <https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers>   |
|  T2V-A14B    |  <https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers>    |
|  I2V-A14B  |   <https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers>   |

### Weight Conversion

The `transformer` part of the downloaded Wan2.2 model weights needs to be converted. Run the weight conversion script:

```shell
mm-convert WanConverter hf_to_mm \
 --cfg.source_path ./weights/Wan-AI/Wan2.2-{TI2V/T2V/I2V}-{5/A14}B-Diffusers/transformer* \
 --cfg.target_path ./weights/Wan-AI/Wan2.2-{TI2V/T2V/I2V}-{5/A14}B-Diffusers/transformer*
```

By further converting the weights to the DCP format and loading the checkpoint in a distributed manner at startup, the peak host-side memory pressure can be reduced (optional). The conversion command is as follows:

```shell
mm-convert WanConverter mm_to_dcp \
 --cfg.source_path ./weights/Wan-AI/Wan2.2-{TI2V/T2V/I2V}-{5/A14}B-Diffusers/transformer* \
 --cfg.target_path ./weights/Wan-AI/Wan2.2-{TI2V/T2V/I2V}-{5/A14}B-Diffusers/transformer*
```

The parameters of the weight conversion script are described as follows.

| Parameter | Description |
| :---------------- | :----------------------- |
| `--cfg.source_path` | Original weight path |
| `--cfg.target_path` | Save path for the converted or partitioned weights |

If you need to convert the weights back to the Hugging Face format, run the weight conversion script:

**Note**: Wan2.2 uses FSDP2 for training. You need to first perform [training weight post-processing](#jump1), and then perform the following operations.

```shell
mm-convert WanConverter mm_to_hf \
 --cfg.source_path path_for_your_saved_weight \
 --cfg.target_path ./converted_weights/Wan-AI/Wan2.2-{TI2V/T2V/I2V}-{5/A14}B-Diffusers/transformer* \
 --cfg.hf_dir weights/Wan-AI/Wan2.2-{TI2V/T2V/I2V}-{5/A14}B-Diffusers/transformer*
```

The parameters of the weight conversion script are described as follows.

| Parameter | Description |
|:------------------|:----------------------------------------------|
| `--cfg.source_path` | Weight path saved by MindSpeed MM |
| `--cfg.target_path` | Converted Hugging Face weight path |
| `--cfg.hf_dir` | Original Hugging Face weight path. The original Hugging Face configuration file needs to be obtained from this directory |

**Note**: For the A14B model, the Hugging Face diffusers weights contain two transformer weights.
In the suffix, transformer corresponds to the high-noise (high) model, and transformer_2 corresponds to the low-noise (low) model.

---

## Pre-Training

### Data Preprocessing

Process the data into the following format:

```bash
</dataset>
  ├──data.json
  ├──videos
  │  ├──video0001.mp4
  │  ├──video0002.mp4
```

Here, videos are stored in `videos/`, and `data.json` contains the information of all video-text pairs in the dataset. An example is as follows:

```json
[
    {
        "path": "videos/video0001.mp4",
        "cap": "Video discrimination1.",
        "num_frames": 81,
        "fps": 24,
        "resolution": {
            "height": 480,
            "width": 832
        }
    },
    {
        "path": "videos/video0002.mp4",
        "cap": "Video discrimination2.",
        "num_frames": 81,
        "fps": 24,
        "resolution": {
            "height": 480,
            "width": 832
        }
    },
    ......
]
```

Modify the `examples/wan2.2/data.txt` file, where each line represents a dataset, the first parameter represents the path of the data folder, and the second parameter represents the path of the `data.json` file, separated by `,`.

### Training

#### Preparations

Before starting, make sure that environment preparation, model weight download, and data preprocessing are complete.

#### Parameter Configuration

Check whether the dataset path, model weight path, parallel parameter configuration, and other configurations are complete.

| Configuration File   |      Field to Modify       | Modification Description      |
| --- | :---: | :--- |
| `examples/wan2.2/{model_size}/{task}/data.json`            |  `from_pretrained`  | Change it to the path of the downloaded tokenizer weights |
| `examples/wan2.2/{model_size}/{task}/pretrain_model*.json` |  `from_pretrained`  | Change it to the path of the downloaded weights (including vae and text_encoder) |
| `examples/wan2.2/{model_size}/{task}/pretrain*.sh`         |   `NPUS_PER_NODE`  | Number of devices per node                                     |
| `examples/wan2.2/{model_size}/{task}/pretrain*.sh`         |       `NNODES`      | Number of nodes                                          |
| `examples/wan2.2/{model_size}/{task}/pretrain*.sh`         |      `LOAD_PATH`    | Path of the pre-trained weights after weight conversion                          |
| `examples/wan2.2/{model_size}/{task}/pretrain*.sh`         |      `SAVE_PATH`    | Path for saving the weights during training                            |
| `examples/wan2.2/{model_size}/{task}/pretrain*.sh`         |        `CP`         | CP size during training (adjust it based on the resolution set during training)   |

**Note**:

1. If the current `LOAD_PATH` is invalid, MindSpeed randomly initializes the model and trains from scratch. To prevent loading failures, pay attention to the warning information in the logs, or check the path validity by yourself.
2. When using the resumable training function, delete the following configurations: `'--downcast-to-bf16'`, `'--no-load-optim'`, `'--no-load-rng'`, `'--no-save-optim'`, and `'--no-save-rng'`.

[Parallelization Configuration Parameter Description]

- CP: sequence parallelism

  - Use case: when the video sequence (resolution × number of frames) is large, you can enable it to reduce memory usage.

  - How to enable: set `CP > 1` in the startup script, for example: CP=2.

  - Constraint: the number of heads (`num_heads`) must be divisible by CP (configured in `examples/wan2.2/{model_size}/{task}/pretrain_model*.json`)

  - Ulysses sequence parallelism is enabled by default.

  - DiT-RingAttention: for DiT RingAttention sequence parallelism, see the [dit_ring_attention](../../docs/en/features/parallel/dit_ring_attention.md).

  - DiT-USP: for DiT USP hybrid sequence parallelism (Ulysses + RingAttention), see the [dit_usp](../../docs/en/features/parallel/dit_usp.md).

  - Note: Wan2.2 uses full attention, which corresponds to general, that is, `--attention-mask-type general`.

- FSDP2

  - Use case: when the model parameter scale is large, you can enable FSDP2 to reduce static memory.

  - How to enable: add `--use-torch-fsdp2`, `--fsdp2-config-path ${fsdp2_config}`, `--untie-embeddings-and-output-weights`, and `--ckpt-format torch_dcp` to `GPT_ARGS` in `examples/wan2.2/{model_size}/{task}/pretrain.sh`. For the `fsdp2_config` configuration, see [FSDP2 documentation](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/en/features/fsdp2.md).
  <a id="jump1"></a>
  - Training weight post-processing: when training with this feature, the saved weights need to be post-processed with the following conversion script before they can be used for inference.

    ```bash
    # Path of the weights saved after training
    save_path="./wandit_weight_save"
    iter_dir="$save_path/iter_$(printf "%07d" $(cat $save_path/latest_checkpointed_iteration.txt))"
    # Target path of the weight conversion
    convert_dir="./dcp_to_torch"
    mkdir -p $convert_dir/release/mp_rank_00
    cp $save_path/latest_checkpointed_iteration.txt $convert_dir/
    echo "release" > $convert_dir/latest_checkpointed_iteration.txt
    python -m torch.distributed.checkpoint.format_utils dcp_to_torch "$iter_dir" "$convert_dir/release/mp_rank_00/model_optim_rng.pt"
    ```

+ Encoder Interleaved Offload
  - Use case: in training scenarios where NPU memory is a bottleneck, you can encode the training input data of multiple steps at a time and then offload the encoder to the CPU, so that the text encoder does not need to reside in memory, reducing memory usage.
    Therefore, online training can be implemented without increasing memory consumption, avoiding manual offline feature extraction. Both T2V and I2V tasks are supported.
  - How to enable: in `xxx_model.json`, set `encoder_offload_interval > 1`. It is recommended to set it to a value greater than 10 based on the actual scenario, which can amortize the performance loss caused by offload.
  - Constraint: when enabled, it is recommended to increase `num_worker` to achieve the best performance; it can be enabled together with Encoder-DP.

#### Starting Training

[5B]

```bash
bash examples/wan2.2/{model_size}/{task}/pretrain.sh
```

[A14B]

```bash
bash examples/wan2.2/{model_size}/{task}/pretrain_{type}.sh
```

### LoRA Fine-Tuning

LoRA fine-tuning of the Wan2.2 A14B t2v model is currently supported in the FSDP2 scenario. Prepare as follows.

#### Preparations

Data processing, weight download, and weight conversion are the same as those in the pre-training chapter.

#### LoRA Weight Conversion (Optional)

If you need to load the LoRA pre-trained weights saved by Diffsynth, you need to complete the following weight conversion on the LoRA weights first.

```bash
mm-convert WanConverter lora_hf_to_mm \
 --cfg.source_path ./weights/Wan-AI/Wan2.2-T2V-A14B-lora \
 --cfg.target_path ./weights/Wan-AI/Wan2.2-T2V-A14B-lora-mm
```

Then convert the weights to the DCP format. The conversion command is as follows:

```shell
mm-convert WanConverter mm_to_dcp \
 --cfg.source_path ./weights/Wan-AI/Wan2.2-T2V-A14B-lora-mm \
 --cfg.target_path ./weights/Wan-AI/Wan2.2-T2V-A14B-lora-dcp
```

The parameters of the weight conversion script are described as follows.

| Parameter | Description |
| :---------------- | :----------------------- |
| `--cfg.source_path` | Original weight path |
| `--cfg.target_path` | Save path for the converted or partitioned weights |

#### Parameter Configuration

The parameter configuration is the same as that in the training chapter. In addition, the following parameters are specific to LoRA fine-tuning.

| Configuration File |        Field to Modify         | Modification Description                         |
|--------------------------------------------------|:-------------------:|:-----------------------------|
| `examples/wan2.2/A14B/t2v/finetune_lora_{low/high}.sh` |       `lora-r`        | Dimension of the LoRA update matrix                  |
| `examples/wan2.2/A14B/t2v/finetune_lora_{low/high}.sh` |     `lora-alpha`      | lora-alpha adjusts the impact of the decomposed matrices on the original matrix |
| `examples/wan2.2/A14B/t2v/finetune_lora_{low/high}.sh` | `lora-target-modules` | List of modules to which LoRA is applied                  |

#### LoRA Weight Loading (Optional)

If you need to load the LoRA pre-trained weights saved by Diffsynth, add the path of the converted LoRA pre-trained weights in the startup script `examples/wan2.2/A14B/t2v/finetune_lora_{low/high}.sh` and modify `GPT_ARGS`. The related configuration modifications are as follows.

```shell
LOAD_PATH="./weights/Wan-AI/Wan2.2-T2V-A14B-Diffusers/transformer/"
LORA_PATH="./weights/Wan-AI/Wan2.2-T2V-A14B-lora-dcp"

# The original --load $LOAD_PATH \ needs to be replaced with --load-base-model $LOAD_PATH \
GPT_ARGS="
...
  --load-base-model $LOAD_PATH \
  --load $LORA_PATH \
...
"
```

#### Starting Fine-Tuning

```bash
bash examples/wan2.2/A14B/t2v/finetune_lora_{low/high}.sh
```

After fine-tuning is complete, you need to first perform [training weight post-processing](#jump1) on the saved LoRA weights, and then use the weight conversion tool to merge the trained LoRA weights with the original weights.

```bash
mm-convert WanConverter merge_lora_to_base \
 --cfg.source_path <./converted_weights/Wan-AI/Wan2.2-T2V-14B-Diffusers/transformer*/> \
 --cfg.target_path <./converted_weights/Wan-AI/Wan2.2-T2V-14B-Diffusers/transformer_merge/> \
 --cfg.lora_path <lora_save_path> \
 --lora_alpha 32 \
 --lora_rank 32
```

The parameters of the weight merging script are described as follows.

| Parameter | Description |
| :---------------- | :----------------------- |
| `--cfg.source_path` | Original weight path |
| `--cfg.target_path` | Save path for the merged weights |
| `--cfg.lora_path` | LoRA weight save path |
| `--lora_alpha` | Adjusts the impact of the decomposed matrices on the original matrix |
| `--lora_rank` | Dimension of the LoRA update matrix |

## Inference

### Preparations

Before starting, make sure that environment preparation and model weight download are complete.

### Parameter Configuration

Check whether the model weight path, parallel parameters, and other configurations are complete.

| Configuration File                                                     |        Field to Modify         | Modification Description                                        |
|----------------------------------------------------------|:-------------------:|:--------------------------------------------|
| `examples/wan2.2/{model_size}/{task}/inference_model.json` |   `from_pretrained`   | Change it to the path of the downloaded weights (including vae, tokenizer, and text_encoder) |
| `examples/wan2.2/samples_t2v_prompts.txt`                  |        File content         | Prompts of the T2V inference task. You can customize them, with one prompt per line             |
| `examples/wan2.2/samples_i2v_prompts.txt`                  |        File content         | Prompts of the I2V inference task. You can customize them, with one prompt per line             |
| `examples/wan2.2/samples_i2v_images.txt`                   |        File content         | First-frame image paths of the I2V inference task. You can customize them, with one image path per line               |
| `examples/wan2.2/{model_size}/{task}/inference_model.json` |      `save_path`      | Save path of the generated video                                   |
| `examples/wan2.2/{model_size}/{task}/inference_model.json` |     `input_size`      | Resolution of the generated video, in the format [t, h, w]                      |
| `examples/wan2.2/{model_size}/{task}/inference_model.json` | `low_noise_predictor` | Weight path of the converted transformer_2 (low-noise) part, which is involved only for the A14B model     |
| `examples/wan2.2/{model_size}/{task}/inference.sh`         |      `LOAD_PATH`      | Weight path of the converted transformer part, which corresponds to the high-noise model for the A14B model       |

### Starting Inference

```shell
bash examples/wan2.2/{model_size}/{task}/inference.sh
```

## Environment Variable Declaration

| Environment Variable | Description | Value Description |
|-------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `ASCEND_SLOG_PRINT_TO_STDOUT` | Whether to enable log printing.                                                           | `0`: Disable log printing to the screen.<br>`1`: Enable log printing to the screen.                                                                   |
| `ASCEND_GLOBAL_LOG_LEVEL`     | Sets the log level of application logs and the log level of each module. Only debug logs are supported.                             | `0`: DEBUG level<br>`1`: INFO level<br>`2`: WARNING level<br>`3`: ERROR level<br>`4`: NULL level, no logs are output |
| `TASK_QUEUE_ENABLE`           | Controls the level of the task_queue operator delivery queue optimization.                                    | `0`: Disabled<br>`1`: Enable level-1 optimization.<br>`2`: Enable level-2 optimization.                                              |
| `COMBINED_ENABLE`             | Sets the combined flag. Setting it to 0 disables this function; setting it to 1 enables it, which is used to optimize scenarios of two non-consecutive combined operators. | `0`: Disabled<br>`1`: Enabled                                                                           |
| `CPU_AFFINITY_CONF`           | Controls the processor affinity of CPU-side operator tasks, that is, binds tasks to cores.                                    | `0` or not set: Core binding is not enabled<br>`1`: Enable coarse-grained core binding.<br>`2`: Enable fine-grained core binding.                                     |
| `HCCL_CONNECT_TIMEOUT`        | Limits the timeout interval of the socket connection establishment process between different devices.                                  | Must be configured as an integer in the range `[120,7200]`. The default value is `120`, in `s`.                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | Controls the behavior of the caching allocator.                                                          | `expandable_segments:<value>`: Enables the expandable segments function of the memory pool, that is, the virtual memory feature.                                            |
| `HCCL_EXEC_TIMEOUT`           | Controls the synchronous waiting time during execution between devices. Within this configuration time, each device process waits for other devices to complete communication synchronization.         | Must be configured as an integer in the range `[68,17340]`. The default value is `1800`, in `s`.                                                    |
| `ACLNN_CACHE_LIMIT`           | Configures the number of operator information entries cached on the host side by the single-operator execution API.                                  | Must be configured as an integer in the range `[1, 10,000,000]`. The default value is `10000`.                                                    |
| `TOKENIZERS_PARALLELISM`      | Controls the behavior of the tokenizer in the Hugging Face transformers library in a multi-threaded environment.    | `False`: Disable parallel tokenization.<br>`True`: Enable parallel tokenization.                                                            |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy. | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. Existing `recordStream` marks are erased through `eraseStream`. This mode holds a weak reference to the tensor and does not extend the tensor's lifetime.<br>`2`: Enable multi-stream memory reuse. `recordStream` marks are skipped. This mode holds a strong reference to the tensor and may extend the tensor's lifetime.<br>`3`: Further optimizes memory reuse based on mode `1`, so that `recordStream` marks can be erased even if the tensor is released in advance. |
| `NPU_ASD_ENABLE`   | Controls whether to enable the feature value detection function of TorchNPU | `0` or not set: Disable feature value detection.<br>`1`: Enable feature value detection. Only exception logs are printed without alarms.<br>`2`: Enable feature value detection and raise alarms.<br>`3`: Enable feature value detection and raise alarms, and the process data is also recorded in info-level logs on the device side. |
| `ASCEND_LAUNCH_BLOCKING`   | Controls whether to enable the synchronous mode when operators are executed. | `0`: Execute in asynchronous mode.<br>`1`: Force operators to run in synchronous mode.                                                               |
| `NPUS_PER_NODE`               | Configures the number of NPUs used on a compute node.                                                  | Integer value (such as `1` and `8`)                                                                            |
