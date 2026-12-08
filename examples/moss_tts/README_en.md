# MOSS-TTS User Guide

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
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Text-Audio Pairs](#1-text-audio-pairs)
  - [Voice Cloning/Reference Audio-Conditioned Training](#2-voice-cloningreference-audio-conditioned-training)
  - [Tokenizer Download](#3-tokenizer-download)
  - [Data Preprocessing](#4-data-preprocessing)
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Start Fine-Tuning](#2-start-fine-tuning)
  - [Weight Restoration](#3-weight-restoration)
- [Environment Variable Declaration](#environment-variable-declaration)

## Version Description

### Reference Implementation

```shell
url=https://github.com/OpenMOSS/MOSS-TTS
commit_id=fd7dac7
```

### Change Log

2026.05.29: First support for the MossTTSDelay model of the MOSS-TTS series

---

<a id="jump1"></a>

## Environment Installation

<a id="jump1.1"></a>

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/en/guides/installation/install_guide.md).

<a id="jump1.2"></a>

### 2. Environment Setup

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git

# Install MindSpeed and its dependencies
git clone -b master https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed
cp -r mindspeed ../MindSpeed-MM/

# Install MindSpeed MM and its dependencies
cd ../MindSpeed-MM
pip install -e .

# Install other dependencies
pip install transformers==5.9.0
pip install -r examples/moss_tts/requirements.txt
```

---

<a id="jump2"></a>

## Weight Download and Conversion

<a id="jump2.1"></a>

### 1. Weight Download

Download the corresponding model weights from Hugging Face.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

- Model address: [MOSS-TTS](https://huggingface.co/OpenMOSS-Team/MOSS-TTS)

Save the downloaded model weights to a local directory.

---

<a id="jump3"></a>

## Dataset Preparation and Processing

<a id="jump3.1"></a>

### 1. Text-Audio Pairs

This format does not require reference audio and is already supported directly.

```jsonl
{"audio":"./data/utt0001.wav","text":"Actually I have found that I am someone who is especially good at observing other people's emotions.","language":"Chinese"}
{"audio":"./data/utt0002.wav","text":"She said she would be here by noon.","language":"English"}
```

<a id="jump3.2"></a>

### 2. Voice Cloning/Reference Audio-Conditioned Training

If the language is known, it is recommended to set `language` and use language names such as `Chinese`, `English`, and `French`.

```jsonl
{"audio":"./data/utt0001.wav","text":"Actually I have found that I am someone who is especially good at observing other people's emotions.","ref_audio":"./data/ref.wav","language":"Chinese"}
{"audio":"./data/utt0002.wav","text":"She said she would be here by noon.","ref_audio":"./data/ref.wav","language":"English"}
```

<a id="jump3.3"></a>

### 3. Tokenizer Download

Download the corresponding Tokenizer files from Hugging Face or the ModelScope library.

- Hugging Face: [MOSS-Audio-Tokenizer](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer);
- ModelScope: [MOSS-Audio-Tokenizer](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer);

After downloading, save the Tokenizer files to a local directory.

<a id="jump3.4"></a>

### 4. Data Preprocessing

Run the code extraction script `prepare_data.py` to convert `train_raw.jsonl` into the training set JSONL file `train_with_codes.jsonl` that contains `audio_codes`.

```bash
python examples/moss_tts/prepare_data.py \
    --model-path ckpt/MOSS-TTS \
    --codec-path ckpt/MOSS-Audio-Tokenizer \
    --device auto \
    --input-jsonl train_raw.jsonl \
    --output-jsonl train_with_codes.jsonl
```

By default, `prepare_data.py` pre-encodes the reference audio automatically. If you only want to encode the target audio, you can disable it explicitly.

```bash
python examples/moss_tts/prepare_data.py \
    --model-path ckpt/MOSS-TTS \
    --codec-path ckpt/MOSS-Audio-Tokenizer \
    --device auto \
    --input-jsonl train_raw.jsonl \
    --output-jsonl train_with_codes.jsonl \
    --skip-reference-audio-codes
```

Where:
`device`: The device used for data extraction
`tokenizer_model_path`: Tokenizer file path
`input_jsonl`: Path of the JSONL file containing the training audio file paths, the corresponding text contents, and the reference audio file paths
`output_jsonl`: Save path of the extracted data file

The example after processing is as follows:

```bash
{"audio":"./data/utt0001.wav","text":"Actually I have found that I am someone who is especially good at observing other people's emotions.","language":"Chinese","audio_codes": [[1995, ..., 901]]}
{"audio":"./data/utt0002.wav","text":"She said she would be here by noon.","language":"English","audio_codes": [[1995, ..., 901]]}
```

---

<a id="jump4"></a>

## Fine-Tuning

<a id="jump4.1"></a>

### 1. Preparation

Before configuring the script, complete the preparatory work, including **environment installation**, **weight download**, and **dataset preparation and processing**. For details, see the corresponding sections.

Modify the model and dataset paths in `moss_tts_delay_config.yaml` according to the actual situation, including fields such as `model_name_or_path` and `dataset_dir`.

<a id="jump4.2"></a>

### 2. Start Fine-Tuning

After configuring the dataset and weight paths in the `moss_tts_delay_config.yaml` file, use the following command to fine-tune MossTTSDelay.

```shell
bash examples/moss_tts/finetune_moss_tts_delay.sh
```

### 3. Weight Restoration

The weights saved after fine-tuning are in the distcp distributed format. To facilitate deployment to inference frameworks, they need to be converted back to the HF format.

```shell
mm-convert MOSSTTSConverter dcp_to_hf \
  --model_assets_dir "ckpt/MOSS-TTS" \
  --load_dir "save_dir/iter_000xxxx/" \
  --save_dir "save_dir/MOSS-TTS-Custom/"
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
