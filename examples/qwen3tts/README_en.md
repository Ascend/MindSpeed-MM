# Qwen3_TTS User Guide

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
  - [Dataset Download](#1-dataset-download-using-the-kan-tts-dataset-as-an-example)
  - [Data Conversion](#2-data-conversion-using-the-kan-tts-dataset-as-an-example)
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Start Fine-Tuning](#2-start-fine-tuning)
  - [Weight Restoration](#3-weight-restoration)
- [Environment Variable Declaration](#environment-variable-declaration)

## Version Description

### Reference Implementation

```shell
url=https://github.com/QwenLM/Qwen3-TTS
commit_id=022e286
```

### Change Log

2026.01.29: First support for the Qwen3-TTS model
2026.05.28: Synchronized the latest code of the Qwen3-TTS original repository; commit_id=022e286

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
pip install transformers==4.57.3
pip install -r examples/qwen3tts/requirements.txt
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

- Model address: [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)

Save the downloaded model weights to a local directory.

---
<a id="jump3"></a>

## Dataset Preparation and Processing

<a id="jump3.1"></a>

### 1. Dataset Download (Using the KAN-TTS Dataset as an Example)

Download the [DAMO Academy Speech KAN-TTS Open Dataset](https://modelscope.cn/datasets/modelscope/DAMO.NLS.KAN-TTS.OpenDataset/files) by yourself and extract it to the project directory.

```shell
# Run the extraction command
unzip -o opentts_data.zip -d opentts_data
```

<a id="jump3.2"></a>

### 2. Data Conversion (Using the KAN-TTS Dataset as an Example)

Run the data format conversion script `process_data.py` to process the data into the corresponding format:

```shell
# Run the data format conversion script
python examples/qwen3tts/process_data.py \
  --opentts_data_path opentts_data \
  --output_jsonl_path train_raw.jsonl \
  --ref_audio_path ref_audio.wav

# Where:
# opentts_data_path: Dataset path
# output_jsonl_path: Save path of the converted data file
# ref_audio_path: Reference audio file path; if the parameter is absent or the reference audio does not exist, a data entry is randomly selected from the dataset as the reference audio
```

The raw data files are processed by the above data conversion script into a JSONL file named `train_raw.jsonl`, where each line is a JSON object containing the following fields.

| Field     | Content |
| ----------- | -------------------------------------------------- |
| `audio`     | Target training audio file path, in wav format; only 24kHz is supported |
| `text`      | Text content corresponding to the target training audio |
| `ref_audio` | Reference audio file path, in wav format |

The converted example is as follows:

```bash
{"audio":"/opentts_data/000001.wav","text":"A delegation came to visit, organized by the county cultural relics bureau.","ref_audio":"/opentts_data/ref.wav"}
{"audio":"/opentts_data/000002.wav","text":"Infrastructure is the prerequisite for industrial development.","ref_audio":"/opentts_data/ref.wav"}
```

### 3. Tokenizer Download

Download the corresponding Tokenizer files from Hugging Face or ModelScope.

- Hugging Face: [Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz)
- ModelScope: [Qwen3-TTS-Tokenizer-12Hz](https://modelscope.cn/models/Qwen/Qwen3-TTS-Tokenizer-12Hz)

After downloading, save the Tokenizer files to a local directory.

### 4. Data Extraction

Run the data extraction script `prepare_data.py` to convert `train_raw.jsonl` into the training set JSONL file `train_with_codes.jsonl` that contains `audio_codes`.

```shell
# Set environment variables
export NON_MEGATRON=true
# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Run the data extraction script
python examples/qwen3tts/prepare_data.py \
  --device npu:0 \
  --tokenizer_model_path /Qwen3-TTS-Tokenizer-12Hz \
  --input_jsonl train_raw.jsonl \
  --output_jsonl train_with_codes.jsonl

# Where:
# device: The device used for data extraction
# tokenizer_model_path: Tokenizer file path
# input_jsonl: Path of the JSONL file containing the training audio file paths, the corresponding text contents, and the reference audio file paths
# output_jsonl: Save path of the extracted data file
```

The processed example is as follows:

```bash
{"audio":"/opentts_data/000001.wav","text": "A delegation came to visit, organized by the county cultural relics bureau.","ref_audio": "/opentts_data/ref.wav","audio_codes": [[1995, ..., 901]]}
{"audio":"/opentts_data/000002.wav","text": "Infrastructure is the prerequisite for industrial development.","ref_audio": "/opentts_data/ref.wav","audio_codes": [[1995, ..., 901]]}
```

---

<a id="jump4"></a>

## Fine-Tuning

<a id="jump4.1"></a>

### 1. Preparation

Before configuring the script, complete the preparatory work, including **environment installation**, **weight download**, and **dataset preparation and processing**. For details, see the corresponding sections.

<a id="jump4.2"></a>

### 2. Start Fine-Tuning

After configuring the dataset and weight paths in the `qwen3tts_config.yaml` file, use the following command to fine-tune Qwen3-TTS:

```shell
bash examples/qwen3tts/finetune_qwen3tts.sh
```

### 3. Weight Restoration

The weights saved after Speaker fine-tuning are in the distcp distributed format. To facilitate deployment to inference frameworks, they need to be converted back to the HF format

```shell
# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/cann/set_env.sh
export NON_MEGATRON=true
mm-convert Qwen3TTSConverter dcp_to_hf \
    --load_dir save_dir/iter_000xxxx/ \
    --save_dir save_dir/Qwen3-TTS-12Hz-1.7B-Custom/ \
    --model_assets_dir ckpt/Qwen3-TTS-12Hz-1.7B-Base/ \
    --speaker_name speaker_ref \
    --speaker_audio_path ref_audio.wav
```

If you only need to convert to the original hf format, use the following command to convert the distcp format weights to the original HF format.

```shell
# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/cann/set_env.sh
export NON_MEGATRON=true
mm-convert Qwen3TTSConverter dcp_to_hf \
    --load_dir save_dir/iter_000xxxx/ \
    --save_dir save_dir/Qwen3-TTS-12Hz-1.7B-Custom/ \
    --model_assets_dir ckpt/Qwen3-TTS-12Hz-1.7B-Base/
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
