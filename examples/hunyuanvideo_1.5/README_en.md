# HunyuanVideo1.5 User Guide

- [HunyuanVideo1.5 User Guide](#hunyuanvideo15-user-guide)
  - [Version Description](#version-description)
    - [Reference Implementation](#reference-implementation)
    - [Change Log](#change-log)
  - [Environment Installation](#environment-installation)
    - [1. Repository Clone](#1-repository-clone)
    - [2. Environment Setup](#2-environment-setup)
    - [3. Decord Setup](#3-decord-setup)
  - [Weight Download](#weight-download)
    - [Weight Download](#weight-download)
  - [Pre-Training](#pre-training)
    - [Data Preprocessing](#data-preprocessing)
    - [Training](#training)
      - [Preparation](#preparation)
      - [Parameter Configuration](#parameter-configuration)
      - [Start Training](#start-training)
  - [Inference](#inference)
    - [Preparation](#preparation-1)
    - [Parameter Configuration](#parameter-configuration-1)
    - [Start Inference](#start-inference)
  - [SSTA Sparse Attention Configuration](#ssta-sparse-attention-configuration)
  - [Environment Variable Declaration](#environment-variable-declaration)

## Version Description

### Reference Implementation

[T2V Task & I2V Task]

```shell
url=https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5
commit_id=bf576ef1d5ddc643cf814b1dff4f4dcc9a7581c7
```

[Inference]

```shell
url=https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5
commit_id=bf576ef1d5ddc643cf814b1dff4f4dcc9a7581c7
```

### Change Log

2026.03.06: First support for HunyuanVideo1.5 T2V inference and I2V training & inference tasks

2026.02.12: First release of the HunyuanVideo1.5 T2V training task

## Environment Installation

[The accompanying environment version is recommended for model development.]

For details, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/en/guides/installation/install_guide.md).

### 1. Repository Clone

Clone the MindSpeed MM repository and go to the root directory of the repository:

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
```

### 2. Environment Setup

Run the following command:

```bash
bash scripts/install.sh --megatron --msid 96bc0a3bf3398bf45ac26e0bded95ee174ac449b && pip install transformers==4.57.1 && pip install -r examples/hunyuanvideo_1.5/requirements.txt
```

### 3. Decord Setup

[X86 Installation]

```bash
pip install decord==0.6.0
```

[Arm Installation]

For `apt` installation, click [this link](https://github.com/dmlc/decord).

For `yum` installation, see [this script](https://github.com/dmlc/decord/blob/master/tools/build_manylinux2010.sh).

---

## Weight Download

1. Download the pre-trained DiT and VAE weights.

    > [!NOTE]
    >
    > If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

    ``` bash
    mkdir HunyuanVideo1.5
    hf download tencent/HunyuanVideo-1.5 --local-dir ./HunyuanVideo1.5
    ```

    Offline link:

    - [tencent/HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5/tree/main)

2. Download the text encoder.

    ``` bash
    hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir ./HunyuanVideo1.5/text_encoder/llm
    hf download google/byt5-small --local-dir ./HunyuanVideo1.5/text_encoder/byt5-small
    modelscope download --model AI-ModelScope/Glyph-SDXL-v2 --local_dir ./HunyuanVideo1.5/text_encoder/Glyph-SDXL-v2
    ```

    Offline links:

    - [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/main)
    - [google/byt5-small](https://huggingface.co/google/byt5-small/tree/main)
    - [AI-ModelScope/Glyph-SDXL-v2](https://modelscope.cn/models/AI-ModelScope/Glyph-SDXL-v2/files)

3. Download the vision encoder.

    ```bash
    hf download black-forest-labs/FLUX.1-Redux-dev --local-dir ./ckpts/vision_encoder/siglip --token <your_hf_token>
    ```

    Offline link:

    - [black-forest-labs/FLUX.1-Redux-dev](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev/tree/main)

The final file structure is as follows:

    ```bash
    MindSpeed-MM/HunyuanVideo1.5
    ├── text_encoder
    │   ├── Glyph-SDXL-v2
    │   │   ├── assets
    │   │   │   ├── color_idx.json
    │   │   │   ├── multilingual_10-lang_idx.json
    │   │   │   └── ...
    │   │   └── checkpoints
    │   │       ├── byt5_model.pt
    │   │       └── ...
    │   ├── llm
    │   └── byt5-small
    └─  scheduler
    └─  transformer
    │   ├── 720p_t2v
    │   │   ├── config.json
    │   │   ├── diffusion_pytorch_model.safetensors
    └─  vae
    └─  scheduler
    └─  vision_encoder
    └─  upsampler
    ```

---

## Pre-Training

### Data Preprocessing

Process the data into the following format:

```bash
</your_dataset_dir>
  ├──data.json
  ├──videos
  │  ├──video0001.mp4
  │  ├──video0002.mp4
```

`videos/` stores the videos, and `data.json` contains the video-text pair information of all videos in the dataset. The specific example is as follows:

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

Modify the file `MindSpeed-MM/examples/hunyuanvideo_1.5/data.txt`, where each line represents a dataset and contains two parameters. The first parameter indicates the path of the data folder, that is, the absolute path of the folder `</your_dataset_dir>` above, and the second parameter indicates the path of the `data.json` file. The two parameters are separated by `,`. The example is as follows:

```shell
/your_dataset_dir,/your_dataset_dir/data.json
```

### Training

#### Preparation

Before starting, confirm that environment preparation, model weight download, and data preprocessing are complete.

#### Parameter Configuration

Check whether the dataset path, model weight path, parallel parameter configuration, and other items are complete.

| Configuration File                                                         | Field to Modify  | Modification Description                                                        |
|--------------------------------------------------------------|:---------------:|:------------------------------------------------------------|
| `examples/hunyuanvideo_1.5/{task}/data.json`                   | `from_pretrained` | Change to the path of the downloaded `Tokenizers: llm, byt5-small` weights                   |
| `examples/hunyuanvideo_1.5/{task}/data.json`                   | `color_ann_path`  | Change to the path of the `color_idx.json` file in the downloaded Glyph-SDXL-v2 model                |
| `examples/hunyuanvideo_1.5/{task}/data.json`                   |  `font_ann_path`  | Change to the path of the `multilingual_10-lang_idx.json` file in the downloaded Glyph-SDXL-v2 model |
| `examples/hunyuanvideo_1.5/{task}/data.json`                   |   `num_frames`    | Number of video frames; it is recommended that the frame count satisfy 4n+1                                            |
| `examples/hunyuanvideo_1.5/{task}/data.json`                   | `min_num_frames`  | Minimum number of video frames; the minimum is 4*1+1                                             |
| `examples/hunyuanvideo_1.5/{task}/model_hunyuanvideo_15.json`  | `from_pretrained` | Change to the path of the downloaded weights (including vae and text_encoder)                         |
| `examples/hunyuanvideo_1.5/{task}/model_hunyuanvideo_15.json`  | `byT5_ckpt_path`  | Change to the path of the downloaded `byt5_model.pt`                                    |
| `examples/hunyuanvideo_1.5/{task}/model_hunyuanvideo_15.json`  | `color_ann_path`  | Change to the path of the `color_idx.json` file in the downloaded Glyph-SDXL-v2 model                |
| `examples/hunyuanvideo_1.5/{task}/model_hunyuanvideo_15.json`  |  `font_ann_path`  | Change to the path of the `multilingual_10-lang_idx.json` file in the downloaded Glyph-SDXL-v2 model |
| `examples/hunyuanvideo_1.5/{task}/pretrain_hunyuanvideo_15.sh` |  `NPUS_PER_NODE`  | Number of devices per node                                                     |
| `examples/hunyuanvideo_1.5/{task}/pretrain_hunyuanvideo_15.sh`             |     `NNODES`      | Number of nodes                                                        |
| `examples/hunyuanvideo_1.5/{task}/pretrain_hunyuanvideo_15.sh`             |    `LOAD_PATH`    | Path of the pre-trained DiT weights; the directory one level below contains the config file                                 |
| `examples/hunyuanvideo_1.5/{task}/pretrain_hunyuanvideo_15.sh`             |    `SAVE_PATH`    | Path of the weights saved during training                                                |

In the above configuration files, `{task}` can be `i2v` or `t2v`; select it according to the training task.

**Note**: When the current `LOAD_PATH` path is invalid, MindSpeed randomly initializes the model and trains from scratch. To prevent loading failures, pay attention to the warning information in the logs, or verify that the path is valid by yourself.

[Parallelization Configuration]:

- FSDP2

  - Usage scenario: When the model parameter scale is large, FSDP2 can be enabled to reduce static memory. It is enabled by default.

  - Enabling method: Add `--use-torch-fsdp2`, `--fsdp2-config-path ${fsdp2_config}`, `--untie-embeddings-and-output-weights`, and `--ckpt-format torch_dcp` to `GPT_ARGS` of `examples/hunyuanvideo_1.5/{task}/pretrain_*.sh`. For the `fsdp2_config` configuration, see [FSDP2 Description](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/en/features/fsdp2.md).
  <a id="jump1"></a>

#### Start Training

[T2V Task]

```bash
bash examples/hunyuanvideo_1.5/t2v/pretrain_*.sh
```

[I2V Task]

```bash
bash examples/hunyuanvideo_1.5/i2v/pretrain_*.sh
```

## Inference

### Preparation

Before starting, confirm that environment preparation and model weight download are complete.

### Parameter Configuration

Check whether the model weight path, parallel parameters, and other configurations are complete.

| Configuration File                                                       |      Field to Modify       | Modification Description                                                        |
|------------------------------------------------------------|:---------------:|:------------------------------------------------------------|
| `examples/hunyuanvideo_1.5/{task}/inference_model_15.json`   | `from_pretrained` | Change to the path of the downloaded weights, including VAE, Tokenizer, Text Encoder, DiT, and Siglip (I2V)  |
| `examples/hunyuanvideo_1.5/{task}/inference_model_15.json`      | `color_ann_path`  | Change to the path of the `color_idx.json` file in the downloaded Glyph-SDXL-v2 model                |
| `examples/hunyuanvideo_1.5/{task}/inference_model_15.json`      |  `font_ann_path`  | Change to the path of the `multilingual_10-lang_idx.json` file in the downloaded Glyph-SDXL-v2 model |
| `examples/hunyuanvideo_1.5/{task}/inference_model_15.json`      | `byT5_ckpt_path`  | Change to the path of the downloaded `byt5_model.pt`                                    |
| `examples/hunyuanvideo_1.5/{task}/inference_model_15.json`      |   `input_size`    | Resolution of the generated video, in the format [t, h, w], which are the video frame count, height, and width respectively; common resolutions are 480p and 720p (9:16)  |
| `examples/hunyuanvideo_1.5/{task}/inference_model_15.json`      |    `save_path`    | Save path of the generated video                                                   |
| `examples/hunyuanvideo_1.5/{task}/samples_prompts.txt`       |      File content       | You can customize your own prompts, one prompt per line                                   |
| `examples/hunyuanvideo_1.5/i2v/samples_images.txt`           |       Image        | You can customize your own images, one image path per line                                      |
| `examples/hunyuanvideo_1.5/{task}/inference_hunyuanvideo.sh` |    `MM_MODEL`    | Path of the configuration file used to control the generation parameters                                             |

In the above configuration files, `{task}` can be `i2v` or `t2v`; select it according to the inference task.

### Start Inference

[T2V Task]

```shell
bash examples/hunyuanvideo_1.5/t2v/inference_*.sh
```

[I2V Task]

```shell
bash examples/hunyuanvideo_1.5/i2v/inference_*.sh
```

## SSTA Sparse Attention Configuration

Selective and Sliding Tile Attention (SSTA) is a block-sparse computation method proposed in HunyuanVideo1.5 for DiT attention computation. It achieves 3D structure awareness by fusing STA (local spatio-temporal neighborhood) and MOBA (global dynamic routing), and relies on NPU fused operators to improve computational efficiency.

Both training and inference configure SSTA through the `predictor` field in the `model_xx.json` configuration file. Inference relies on the official sparse weights. You can configure the officially used SSTA distillation-trained weights in `examples/hunyuanvideo_1.5/i2v/inference_model_cfg_distill_sparse.json` for inference. When SSTA is enabled, the default core configuration is as follows:

```json
"attn_mode": "flex-block-attn",
"attn_param": {
    "win_size": [[3, 3, 3]],
    "tile_size": [6, 8, 8],
    "ssta_topk": 64,
    "ssta_threshold": 0.0,
    "ssta_lambda": 0.7,
    "ssta_sampling_type": "importance",
    "ssta_adaptive_pool": null,
    "attn_sparse_type": "ssta",
    "attn_pad_type": "zero",
    "attn_use_text_mask": 1,
    "attn_mask_share_within_head": 0
}
```

[Usage Constraints]

- SSTA depends on `torch_npu.npu_block_sparse_attention` and must run in an Ascend NPU environment that supports this operator.
- It is recommended to retain the default parameters such as `tile_size`, `win_size`, and `ssta_topk`. If the parameters are modified, the model needs to be retrained. To adjust the parameters, make sure that `BlockSize` (that is, the product of `tile_size`) is a multiple of 128.

## Environment Variable Declaration

| Environment Variable                      | Description                                                                 | Value Description                                                                                         |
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
