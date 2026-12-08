# MiMo V2.5 User Guide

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
  - [Dataset Download](#1-dataset-download-using-the-coco2017-dataset-as-an-example)
  - [Text-Only or Mixed Image/No-Image Training Data](#2-text-only-or-mixed-imageno-image-training-data-using-llava-instruct-150k-as-an-example)
- [Training](#training)
  - [Preparation](#1-preparation)
  - [Start Training](#2-start-training)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

```shell
url=https://huggingface.co/XiaomiMiMo/MiMo-V2.5/tree/main
commit_id=13b5e3f
```

### Change Log

2026.04.30: First support for the MiMo V2.5 model

---
<a id="jump1"></a>

## Environment Installation

<a id="jump1.1"></a>

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/tree/master/docs/en/guides/installation/install_guide.md).

<a id="jump1.2"></a>

### 2. Environment Setup

Clone the MindSpeed MM repository and go to the root directory of the repository:

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
```

Run the following command for one-click installation:

```bash
bash scripts/install.sh --msbranch master && pip install transformers==5.2.0 accelerate==1.2.0
```

---

<a id="jump2"></a>

## Dataset Preparation and Processing

<a id="jump2.1"></a>

### 1. Dataset Download (Using the COCO2017 Dataset as an Example)

(1) You need to download the [COCO2017 dataset](https://cocodataset.org/#download) by yourself and extract it to the `./data/COCO2017` folder in the project directory.

(2) Obtain the annotation file of the image dataset ([LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/tree/main)) and download it to the `./data/` path.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

(3) Run the data conversion script `python mindspeed_mm/fsdp/tools/data_tool/llava_instruct_2_mllm_demo_format.py`. After conversion, the reference data directory structure is as follows:

   ```shell
   $playground
   ├── data
       ├── COCO2017
           ├── train2017

       ├── llava_instruct_150k.json
       ├── mllm_format_llava_instruct_data.json
       ...
   ```

---
Reading multiple datasets separated by `,` (note that no space is allowed) is currently supported. To configure it, change the `DATASET_PATH` parameter in `mimov2_5_config.yaml` from `/data/mllm_format_llava_instruct_data.json` to `/data/mllm_format_llava_instruct_data.json,/data/mllm_format_llava_instruct_data2.json`.

Also note the `data->dataset_param->basic_parameters->max_samples` configuration in `mimov2_5_config.yaml`. It limits the data read to `max_samples` entries, which allows you to quickly verify the functionality. For formal training, you can remove this parameter to read all the data.

<a id="jump2.2"></a>

### 2. Text-Only or Mixed Image/No-Image Training Data (Using LLaVA-Instruct-150K as an Example)

The framework now supports text-only and mixed data (mixed training with and without images).

When constructing the data, keep the `image` key for data that contains images.

```python
{
  "id": your_id,
  "image": your_image_path,
  "conversations": [
      {"from": "human", "value": your_query},
      {"from": "gpt", "value": your_response},
  ],
}
```

When constructing the data, you can remove the `image` key for text-only data.

```python
{
  "id": your_id,
  "conversations": [
      {"from": "human", "value": your_query},
      {"from": "gpt", "value": your_response},
  ],
}
```

---

<a id="jump3"></a>

## Training

<a id="jump3.1"></a>

### 1. Preparation

Before configuring the script, complete the preparatory work, including **environment installation** and **dataset preparation and processing**. For details, see the corresponding sections. Currently, only the functional verification of a reduced-layer model on a single node has been validated. You need to download the model configuration file (the weight file is optional), modify the number of model layers in `config.json` as required, and synchronously modify the number of machines required in the launch script.

<a id="jump3.2"></a>

### 2. Start Training

After configuring the dataset path in the `mimov2_5_config.yaml` file, use the following command to train MiMo V2.5:

```shell
bash examples/mimov2_5/finetune_mimov2_5.sh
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
