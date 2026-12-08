# FunASR User Guide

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
  - [Dataset Download](#1-dataset-download)
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Start Fine-Tuning](#2-start-fine-tuning)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

```shell
url=https://github.com/FunAudioLLM/Fun-ASR
commit_id=d9ba359
url=https://github.com/modelscope/FunASR
commit_id=42b6d3b
```

### Change Log

2026.03.09: First support for FunASR training

---

## Environment Installation

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/en/guides/installation/install_guide.md).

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
```

**Note**: The sudachipy environment requires rust to be installed before installation. If you encounter problems, perform the following operations according to your environment type before installing other dependencies.

**Conda environment**:

```bash
conda install -c conda-forge rust
conda install -c conda-forge sudachipy sudachidict-core
```

**Other environments**:

```bash
# Ubuntu installation command: sudo apt-get install rustc cargo

# CentOS installation command: sudo yum install rust cargo

# Install sudachipy and the dictionary
pip install sudachipy sudachidict-core --only-binary :all: --no-cache-dir
```

```bash
# Install other dependencies
git clone https://github.com/modelscope/FunASR.git
cd FunASR
git checkout 42b6d3b
pip install -e .
cd ..
pip install -r examples/funasr/requirements.txt
```

---

## Weight Download and Conversion

### 1. Weight Download

Download the corresponding model weights from Hugging Face.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

- Model address: [Fun-ASR-Nano-2512](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)

Save the downloaded model weights to a local directory.

---

## Dataset Preparation and Processing

### 1. Dataset Download

(Using the funasr-demo dataset as an example)

```bash
git clone https://github.com/FunAudioLLM/Fun-ASR.git
```

Download the dataset offline:

```bash
git clone https://www.modelscope.cn/datasets/FunAudioLLM/funasr-demo.git
```

Convert the dataset path:

```bash
# Modify the paths and run the data path conversion script
# input_dir: data path of Fun-ASR
# output_file: save path
# local_prefix: funasr-demo path
python examples/funasr/data_conversion.py \
    --input_dir "./Fun-ASR/data" \
    --output_dir "./examples/funasr" \
    --remote_prefix '!https://modelscope.cn/datasets/FunAudioLLM/funasr-demo/resolve/master' \
    --local_prefix "./funasr-demo"
```

## Fine-Tuning

### 1. Preparation

Before configuring the script, complete the preparatory work, including **environment installation**, **weight download**, and **dataset preparation and processing**. For details, see the corresponding sections.

### 2. Start Fine-Tuning

Configure the dataset and weight paths in the `examples/funasr/funasr_config.yaml` file.

1. Set `model_name_or_path` to the directory where the local weights are located.
2. Set `train_data_set_list` and `val_data_set_list` to the jsonl paths saved after data conversion.

Use the following command to start the FunASR fine-tuning task:

```shell
bash examples/funasr/finetune_funasr.sh
```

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

## Notes

1. If the build fails when installing the FunASR package, the temporary build environment may have downloaded the latest version of the setuptools package, which causes the build to fail. It is recommended to use the `--no-build-isolation` argument in the `pip install` command.
