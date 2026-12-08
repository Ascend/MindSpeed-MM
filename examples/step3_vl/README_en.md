# Step3-VL User Guide

<p align="left">
</p>

## Contents

- [Version Description](#version-description)
  - [Reference Implementation](#reference-implementation)
  - [Change Log](#change-log)
- [Environment Installation](#environment-installation)
  - [1. Environment Preparation](#1-environment-preparation)
  - [2. Environment Setup](#2-environment-setup)
- [Weight Preparation](#weight-preparation)
  - [1. Model Download](#1-model-download)
  - [2. Current Integration Notes](#2-current-integration-notes)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
- [Fine-Tuning](#fine-tuning)
  - [1. Preparation](#1-preparation)
  - [2. Parameter Configuration](#2-parameter-configuration)
  - [3. Start Fine-Tuning](#3-start-fine-tuning)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

```shell
url=https://huggingface.co/stepfun-ai/Step3-VL-10B
```

### Change Log

2026.05.28: First support for Step3-VL FSDP2

---

## Environment Installation

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](../../docs/en/guides/installation/install_guide.md).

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
```

---

## Weight Preparation

### 1. Model Download

Download the Step3-VL-10B model from Hugging Face.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

- [stepfun-ai/Step3-VL-10B](https://huggingface.co/stepfun-ai/Step3-VL-10B)

### 2. Current Integration Notes

The current Step3-VL integration uses the `trust_remote_code` loading method with a local Hugging Face directory.

Make sure the following files are kept in the model directory:

```shell
config.json
configuration_step_vl.py
modeling_step_vl.py
processing_step3.py
tokenizer_config.json
tokenizer.json
vocab.json
merges.txt
model-*.safetensors
```

---

## Dataset Preparation and Processing

- Training with a **real dataset**: see [Building Data for VL Models · Using a Real Dataset](../../docs/en/features/data/building_data_for_VLModel.md#real-data) (download COCO2017 → download the LLaVA-Instruct-150K annotations → run the conversion script to generate `mllm_format_llava_instruct_data.json`).
- Functional/performance testing with **mock data**: see [Building Data for VL Models · Using Mock Data](../../docs/en/features/data/building_data_for_VLModel.md#mock-data).

## Fine-Tuning

### 1. Preparation

Before configuring the scripts, complete the preparatory work, including: **environment installation**, **weight preparation**, and **dataset preparation and processing**.

### 2. Parameter Configuration

Modify the following fields in `examples/step3_vl/step3_vl_10b_config.yaml` according to the actual situation:

```yaml
data:
  dataset_param:
    preprocess_parameters:
      model_name_or_path: ./ckpt/hf_path/Step3-VL-10B
      trust_remote_code: true
    basic_parameters:
      dataset_dir: /path/to/datasets
      dataset: /path/to/datasets/jsonl
      template: step3_vl

  dataloader_param:
    collate_param:
      model_name: step3_vl

model:
  model_id: step3_vl
  model_name_or_path: ./ckpt/hf_path/Step3-VL-10B
  trust_remote_code: true

training:
  plugin:
    - mindspeed_mm/fsdp/models/step3_vl
    - mindspeed_mm/fsdp/data/datasets/huggingface
```

You can adjust the following as needed:

- `training.train_iters`
- `training.save_interval`
- `model.freeze`

### 3. Start Fine-Tuning

After modifying the environment variables in `examples/step3_vl/finetune_step3_vl_10b.sh`, run:

```bash
bash examples/step3_vl/finetune_step3_vl_10b.sh
```

---

## Environment Variable Declaration

The following environment variables are used in the Step3-VL example scripts:

| Environment Variable | Description | Value Description |
| --- | --- | --- |
| `NON_MEGATRON` | Selects the MindSpeed MM FSDP2 plugin-based training entry | `true`: Enable the non-Megatron training path |
| `HCCL_CONNECT_TIMEOUT` | Socket connection establishment timeout between devices in distributed scenarios | Integer, range `[120,7200]`, in `s` |
| `PYTORCH_NPU_ALLOC_CONF` | Controls the behavior of the NPU caching allocator | `expandable_segments:True`: Enable virtual memory expandable segments |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. The existing `recordStream` mark is erased through `eraseStream`. This mode holds a weak reference to the tensor and does not extend the tensor lifecycle.<br>`2`: Enable multi-stream memory reuse. The `recordStream` mark is skipped. This mode holds a strong reference to the tensor and may extend the tensor lifecycle.<br>`3`: Further optimizes memory reuse based on mode `1`, so that the `recordStream` mark can be erased even if the tensor is released in advance. |
| `TASK_QUEUE_ENABLE` | Controls the task_queue operator delivery queue optimization level | `0`: Disabled; `1`: Enable Level 1; `2`: Enable Level 2 |
| `CPU_AFFINITY_CONF` | Controls the processor affinity of CPU-side operator tasks | `0` or not set: Disabled; `1`: Coarse-grained core binding; `2`: Fine-grained core binding |

---

## Notes

1. `model.model_name_or_path` and `data.dataset_param.preprocess_parameters.model_name_or_path` must point to the same local Step3-VL directory.
2. The model plugin reads the remote code path from `model.model_name_or_path` in the launch YAML.
3. The current implementation depends on the local remote code, and files such as `modeling_step_vl.py` and `processing_step3.py` in the model directory must not be deleted.
4. The current integration covers only the image SFT path and does not support video or audio input.
5. Before running, modify parameters such as `set_env.sh` and `NPUS_PER_NODE` in `examples/step3_vl/finetune_step3_vl_10b.sh` according to the actual environment.
