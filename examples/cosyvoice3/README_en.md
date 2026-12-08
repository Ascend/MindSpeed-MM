# CosyVoice3 User Guide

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
  - [Data Preprocessing](#2-data-preprocessing)
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Start Fine-Tuning](#2-start-fine-tuning)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

```shell
url=https://github.com/FunAudioLLM/CosyVoice
commit_id=1822c5c
```

### Change Log

2026.02.14: First support for CosyVoice3 training

---

## Environment Installation

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/tree/master/docs/en/guides/installation/install_guide.md).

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

# Install other dependencies
# In the Python 3.12 environment, install the pinned versions of setuptools and NumPy/SciPy first, and then install the remaining dependencies
pip install "setuptools<=81.0.0" "numpy==1.26.4" "scipy==1.13.1"
pip install --no-build-isolation -r examples/cosyvoice3/requirements.txt
```

> [!NOTE]
>
> In the Python 3.12 environment, `pyworld==0.3.4` needs to be built from source and is not yet compatible with the C API of NumPy 2.x. Building `openai-whisper` depends on `pkg_resources`, which has been removed in new versions of setuptools (82 and later). Because pip builds all source packages first and then installs whatever versions listed in requirements, the pinned versions in `requirements.txt` are not visible at the build stage. Therefore, you must install `setuptools<=81.0.0`, `numpy==1.26.4`, and `scipy==1.13.1` separately first. Do not remove the preceding installation steps. `--no-build-isolation` makes the build process use the already downgraded setuptools in the current environment.

---

## Weight Download and Conversion

### 1. Weight Download

Download the corresponding model weights from Hugging Face.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

- Model address: [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512).

Save the downloaded model weights to a local directory.

---

## Dataset Preparation and Processing

### 1. Dataset Download

(Using the train-clean-100 dataset in the LibriTTS corpus as an example)

You need to download the [open-source train-clean-100 dataset](https://openslr.trmal.net/resources/60/train-clean-100.tar.gz) from the [LibriTTS corpus](https://www.openslr.org/60/) yourself and extract it to the project directory.

```shell
# Run the extraction command
tar -xzvf train-clean-100.tar.gz
```

### 2. Data Preprocessing

Modify the `data_dir` and `pretrained_model_dir` configurations in the data preprocessing script `examples/cosyvoice3/data_preprocess.sh`, and then run the data preprocessing script.

```shell
# Modify the paths and run the data format conversion script. The preprocessed data is saved in the ./data path by default
# data_dir: change it to the local dataset path. If the local path is /data/LibriTTS, change it to /data
# pretrained_model_dir: change it to the path of the locally downloaded weights

bash examples/cosyvoice3/data_preprocess.sh
```

## Fine-Tuning

### 1. Preparation

Before configuring the scripts, complete the preparatory work, including **environment installation**, **weight download**, and **dataset preparation and processing**. For details, see the corresponding sections.

### 2. Start Fine-Tuning

Configure the dataset and weight paths in the `examples/cosyvoice3/cosyvoice3_config.yaml` file.

1. Change all `<local_path>` to the directory where the local weights are stored.
2. Change `DATASET_PATH` to the parquet path saved after data preprocessing. If the train-clean-100 dataset is used and the preceding commands are executed, no modification is required.
3. Add the `"attn_implementation": "flash_attention_2"` field to the `Fun-CosyVoice3-0.5B-2512/CosyVoice-BlankEN/config.json` configuration file of the local weights to enable flash_attention_2 for training acceleration.

Use the following command to start the CosyVoice3 fine-tuning task:

```shell
bash examples/cosyvoice3/finetune_cosyvoice3.sh
```

## Environment Variable Declaration

| Environment Variable                       | Description                                                                 | Value Description                                                                                         |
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

1. If the build fails when installing the openai-whisper package, the temporary build environment created may have downloaded the latest version of the setuptools package, causing the build to fail. You are advised to use the `--no-build-isolation` parameter in the `pip install` command.
