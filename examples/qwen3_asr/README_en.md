# Qwen3-ASR-1.7B User Guide

<p align="left">
</p>

## Contents

- [Version Description](#version-description)
  - [Reference Implementation](#reference-implementation)
  - [Change Log](#change-log)
- [Environment Installation](#environment-installation)
  - [Environment Preparation](#1-environment-preparation)
  - [Environment Setup](#2-environment-setup)
- [Weight Download and Conversion](#weight-download-and-conversion)
  - [Weight Download](#1-weight-download)
  - [Weight Loading](#2-weight-loading)
  - [Weight Saving](#3-weight-saving)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Dataset Download](#1-dataset-download)
  - [Dataset Processing](#2-dataset-processing)
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Parameter Configuration](#2-parameter-configuration)
  - [Start Fine-Tuning](#3-start-fine-tuning)
- [Environment Variable Declaration](#environment-variable-declaration)

## Version Description

### Reference Implementation

```shell
1. Qwen3-ASR official repository: https://github.com/QwenLM/Qwen3-ASR
   - Referenced the implementation of components such as the audio encoder, text decoder, and cross-attention
   - Used the official data processing and feature extraction logic

2. MindSpeed MM example
   - Referenced the training script structure of other models (such as Whisper and Qwen2-VL)
   - Followed the model registration and data loading specifications of MindSpeed-MM
```

### Change Log

2026.4.30: First support for the Qwen3-ASR model

---
<a id="jump1"></a>

## Environment Installation

<a id="jump1.1"></a>

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](../../docs/en/guides/installation/install_guide.md).

<a id="jump1.2"></a>

### 2. Environment Setup

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git

# Install MindSpeed and its dependencies
git clone https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed
cp -r mindspeed ../MindSpeed-MM/

# Install MindSpeed MM and its dependencies
cd ../MindSpeed-MM
pip install -e .

# The Qwen3-ASR plugin requires transformers 4.57.6
python -m pip install transformers==4.57.6

# Install audio processing dependencies
pip install librosa==0.11.0 soundfile==0.13.1
```

---

<a id="jump2"></a>

## Weight Download and Conversion

<a id="jump2.1"></a>

### 1. Weight Download

Download the corresponding model weights from Hugging Face.

- Model address: [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)

Save the downloaded model weights to the local `ckpt/hf_path/Qwen3-ASR-1.7B` directory.

<a id="jump2.2"></a>

### 2. Weight Loading

When MindSpeed MM loads the Qwen3-ASR model, the weights in Hugging Face format must first be converted to the DCP format.

```bash
mm-convert GenericDCPConverter hf_to_dcp \
--hf_dir ./ckpt/hf_path/Qwen3-ASR-1.7B \
--dcp_dir ./ckpt/mm_path/Qwen3-ASR-1.7B-dcp-tie-noprefix \
--tie_weight_mapping '{"thinker.lm_head.weight":"thinker.model.embed_tokens.weight"}'

# The converted directory structure is as follows:
# ———— Qwen3-ASR-1.7B-dcp-tie-noprefix
#   |—— release
#   |—— latest_checkpointed_iteration.txt

# Where:
# hf_dir: Original Hugging Face model directory.
# dcp_dir: Save directory of the converted DCP weights.
# tie_weight_mapping: Shared weight mapping relationship.
```

In addition, set the `init_model_with_meta_device` parameter to `true` in `qwen3_asr_1.7B_config.yaml`, and set the `load` parameter to the converted DCP weight path (pointing to the directory one level above the `release` folder).

<a id="jump2.3"></a>

### 3. Weight Saving

The weights saved by MindSpeed MM training are in DCP format. After fine-tuning is complete, the DCP format weights can be converted to Hugging Face format for inference deployment or weight export. For details about the conversion tool, see the *[checkpointer_guide](../../docs/en/guides/development/checkpointer_guide.md)*.

An example of the DCP weight directory structure to be converted is as follows:

```bash
# An example of the dcp weight directory structure to be converted is as follows:
# ———— iter_0000001
#   |—— .metadata
#   |—— *.distcp

# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/cann/set_env.sh

NON_MEGATRON=true python -m mindspeed_mm.fsdp.tasks.checkpoint.converter dcp_to_hf \
--model_id qwen3_asr \
--dcp_dir ./save_dir/qwen3_asr/iter_0000001 \
--hf_dir ./ckpt/hf_path/Qwen3-ASR-1.7B-dcp2hf \
--origin_hf_dir ./ckpt/hf_path/Qwen3-ASR-1.7B \
--plugin mindspeed_mm/fsdp/models/qwen3_asr \
--num_workers 0

# Where:
# model_id: Model registration name; it is configured as qwen3_asr for Qwen3-ASR.
# dcp_dir: Directory of the saved DCP format weights; iter_0000001 indicates the weights saved at step 1.
# hf_dir: Save directory of the converted Hugging Face weights.
# origin_hf_dir: Original Hugging Face model directory, which must be the same as the directory used in hf_to_dcp.
# plugin: Qwen3-ASR model plugin directory, used to complete model registration.
# num_workers: Number of parallel conversion processes; 0 means serial, and it can be adjusted according to the storage I/O capability.
```

---
<a id="jump3"></a>

## Dataset Preparation and Processing

<a id="jump3.1"></a>

### 1. Dataset Download

Users can download the [Common Voice Scripted Speech 25.0 - Chinese (China)](https://mozilladatacollective.com/datasets/cmn3iaztg00e4mb070uvufz7q) by themselves and extract it to the `./data/cv-corpus-25.0-2026-03-09/` folder in the project directory.

<a id="jump3.2"></a>

### 2. Dataset Processing

The Qwen3-ASR example uses json/jsonl data. Each sample must contain at least the audio path and the target text; the audio path can be an absolute path or a relative path with respect to `dataset_dir`.

The recommended concise format is as follows:

```json
{
  "audio": "audio/demo_zh.wav",
  "prompt": "Please transcribe the audio into Chinese.",
  "text": "Welcome to use the Qwen speech recognition model."
}
```

You can also use the `messages` field to organize system/user/assistant information; the data loader extracts the target text from the assistant message:

```json
{
  "audio": "audio/demo_en.wav",
  "messages": [
    {"role": "system", "content": "Transcribe the speech in the audio."},
    {"role": "user", "content": "<audio>"},
    {"role": "assistant", "content": "Welcome to Qwen speech recognition."}
  ]
}
```

## Fine-Tuning

<a id="jump4.1"></a>

### 1. Preparation

Before configuring the script, complete the preparatory work, including **environment installation**, **weight download and conversion**, and **dataset preparation and processing**. For details, see the corresponding sections.

<a id="jump4.2"></a>

### 2. Parameter Configuration

Modify the dataset and weight paths in `qwen3_asr_1.7B_config.yaml` according to the actual situation, including fields such as `model_name_or_path`, `dataset_dir`, `dataset`, `load`, and `save`. Among them, `load` must be configured as the DCP directory generated after weight conversion, for example, `./ckpt/mm_path/Qwen3-ASR-1.7B-dcp-tie-noprefix`.

### 3. Start Fine-Tuning

After configuring the dataset and weight paths in the `qwen3_asr_1.7B_config.yaml` file, use the following command to fine-tune Qwen3-ASR:

```shell
bash examples/qwen3_asr/finetune_qwen3_asr_1.7B.sh
```

<a id="jump10"></a>

## Environment Variable Declaration

| Environment Variable          | Description                                                        | Value Description                                                                            |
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

---
