# Kimi-K2.5/K2.6/K2.7-Code User Guide

<p align="left">
</p>

## Contents

- [Version Description](#version-description)
  - [Reference Implementation](#reference-implementation)
  - [Change Log](#change-log)
- [Environment Installation](#environment-installation)
  - [Environment Preparation](#1-environment-preparation)
  - [Environment Setup](#2-environment-setup)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
- [Training](#training)
  - [Preparation](#1-preparation)
  - [Parameter Configuration](#2-parameter-configuration)
  - [Start Training](#3-start-training)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

**Kimi-K2.5**

```shell
url=https://huggingface.co/moonshotai/Kimi-K2.5/tree/main
commit_id=3367c8d
```

**Kimi-K2.6**

```shell
url=https://huggingface.co/moonshotai/Kimi-K2.6/tree/main
commit_id=7eb5002
```

**Kimi-K2.7-Code**

```shell
url=https://huggingface.co/moonshotai/Kimi-K2.7-Code/tree/main
commit_id=74797c9
```

### Change Log

2026.02.13: First support for the Kimi-K2.5 model

2026.06.05: First support for the Kimi-K2.6 model

2026.08.11: First support for the Kimi-K2.7-Code model

---
<a id="jump1"></a>

## Environment Installation

<a id="jump1.1"></a>

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/tree/master/docs/en/guides/installation/install_guide.md).

<a id="jump1.2"></a>

### 2. Environment Setup

Run the following command for one-click installation:

```bash
bash scripts/install.sh --msbranch master && pip install tiktoken==0.12.0
```

---

<a id="jump2"></a>

## Dataset Preparation and Processing

- Training with a **real dataset**: see [Building Data for VL Models · Using a Real Dataset](../../docs/en/features/data/building_data_for_VLModel.md#real-data) (download COCO2017 → download the LLaVA-Instruct-150K annotations → run the conversion script to generate `mllm_format_llava_instruct_data.json`).
- Functional/performance testing with **mock data**: see [Building Data for VL Models · Using Mock Data](../../docs/en/features/data/building_data_for_VLModel.md#mock-data).

## Training

<a id="jump3.1"></a>

### 1. Preparation

Download the following files from Hugging Face and place them in the local `mindspeed_mm/fsdp/models/kimik2_5` path.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

- [Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5/tree/main)
- [Kimi-K2.6](https://huggingface.co/moonshotai/Kimi-K2.6/tree/main)
- [Kimi-K2.7-Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code/tree/main)

> **Note**: Kimi-K2.5, Kimi-K2.6, and Kimi-K2.7-Code share the same model code directory `mindspeed_mm/fsdp/models/kimik2_5`; only the weight files differ.

Take Kimi-K2.5 as an example:

```shell
# Set HF_PATH to the directory that stores the files downloaded from Hugging Face
HF_PATH="/download/Kimi-K2.5"
# Set MM_PATH to the MindSpeed MM root directory path
MM_PATH="/home/workspace/MindSpeed-MM"

cd ${HF_PATH}
cp -f \
  chat_template.jinja \
  config.json \
  configuration_deepseek.py \
  configuration_kimi_k25.py \
  generation_config.json \
  kimi_k25_processor.py \
  kimi_k25_vision_processing.py \
  preprocessor_config.json \
  tiktoken.model \
  tokenizer_config.json \
  tool_declaration_ts.py \
  ${MM_PATH}/mindspeed_mm/fsdp/models/kimik2_5/
cd ${MM_PATH}
```

The Kimi-K2.5/K2.6/K2.7-Code models require multi-node training configuration. To start multi-node training, modify the `MASTER_ADDR`, `NNODES`, and `NODE_RANK` variables in the launch script.

``` shell
MASTER_ADDR: IP address of the master node
NNODES: Total number of nodes
NODE_RANK: Index of the current node
```

Before configuring the script, complete the preparatory work, including **environment installation** and **dataset preparation and processing**. For details, see the corresponding sections.

<a id="jump3.2"></a>

### 2. Parameter Configuration

The following configuration items are set in `kimik2_5_config.yaml`.

| Configuration Item | Configuration Path | Parameter Description | Adjustment Description |
|--------|----------|----------|----------|
| `ulysses_parallel_size` | `parallel` | ulysses-cp size | Not enabled when the value is 1; adjust it according to the actual situation. |
| `num_to_forward_prefetch` | `parallel->fsdp_plan` | Prefetch the parameters of subsequent layers during forward computation. | Reduces the communication wait overhead. |
| `num_to_backward_prefetch` | `parallel->fsdp_plan` | Prefetch the parameters of subsequent layers during backward computation. | Reduces the communication wait overhead. |
| `enable_preload` | `data->dataloader_param` | Data preloading switch | When enabled, data loading overlaps with computation, which reduces the training wait time. |
| `enable_activation_offload` | `features` | Switch for offloading activations to host-side memory | When enabled, device memory usage is reduced; `apply_modules` specifies the modules for which this feature is enabled. |
| `enable_chunk_mbs` | `features` | Whether to enable the ChunkMBS feature | Must be used together with `chunkmbs_plan`; when enabled, the MicroBatch dimension is split into multiple micro-chunks that are computed in sequence, which compresses the activation memory peak and improves training throughput. |
| `chunkmbs_plan` | `features` | ChunkMBS partitioning policy configuration | Takes effect only when `enable_chunk_mbs` is enabled, and contains subfields such as `chunk_mbs`, `batch_dim`, `chunk_arg_indexs`, and `chunk_kwarg_names`. For details, see the [ChunkMBS documentation](../../docs/en/features/optimization/chunkmbs.md). |

<a id="jump3.3"></a>

### 3. Start Training

(1) Modify the `data->dataset_param->basic_parameters->dataset` field in `kimik2_5_config.yaml` to configure the actual dataset path.

(2) Start training.

```shell
bash examples/kimik2_5/finetune_kimik2_5.sh
```

<a id="jump4"></a>

## Environment Variable Declaration

| Environment Variable          | Description                                                        | Value Description                                                                            |
|-------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `TASK_QUEUE_ENABLE`           | Controls the level of the task_queue operator delivery queue optimization.                                    | `0`: Disabled<br>`1`: Enable level-1 optimization.<br>`2`: Enable level-2 optimization.                                              |
| `CPU_AFFINITY_CONF`           | Controls the processor affinity of CPU-side operator tasks, that is, binds tasks to cores.                                    | `0` or not set: Core binding is not enabled<br>`1`: Enable coarse-grained core binding.<br>`2`: Enable fine-grained core binding.                                     |
| `HCCL_CONNECT_TIMEOUT`        | Limits the timeout interval of the socket connection establishment process between different devices.                                  | Must be configured as an integer in the range `[120,7200]`. The default value is `120`, in `s`.                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | Controls the behavior of the caching allocator.                                                          | `expandable_segments:<value>`: Enables the expandable segments function of the memory pool, that is, the virtual memory feature.                                            |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy. | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. Existing `recordStream` marks are erased through `eraseStream`. This mode holds a weak reference to the tensor and does not extend the tensor's lifetime.<br>`2`: Enable multi-stream memory reuse. `recordStream` marks are skipped. This mode holds a strong reference to the tensor and may extend the tensor's lifetime.<br>`3`: Further optimizes memory reuse based on mode `1`, so that `recordStream` marks can be erased even if the tensor is released in advance. |

---

<a id="jump5"></a>

## Notes
