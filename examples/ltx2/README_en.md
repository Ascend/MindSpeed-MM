# LTX2 User Guide (FSDP2)

<p align="left">
</p>

## Contents

- [Version Description](#version-description)
  - [Reference Implementation](#reference-implementation)
  - [Change Log](#change-log)
- [Prerequisites](#prerequisites)
  - [Download Model Files](#1-download-model-files)
- [Environment Installation](#environment-installation)
  - [Environment Preparation](#1-environment-preparation)
  - [Environment Setup](#2-environment-setup)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Data Format (ltx2_precomputed)](#1-data-format-ltx2_precomputed)
    - [Dataset Data Format](#11-dataset-data-format)
  - [Preprocessing Script (Generate .precomputed)](#2-preprocessing-script-generate-precomputed)
    - [Basic Preprocessing (Video Only, t2v)](#21-basic-preprocessing-video-only-t2v)
    - [Preprocessing with Audio (t2av)](#22-preprocessing-with-audio-t2av)
    - [Preprocessed Directory Structure](#23-preprocessed-directory-structure)
- [Training](#training)
  - [Preparation](#1-preparation)
  - [Configuration File Description](#2-configuration-file-description)
  - [Start Training (t2v / t2av)](#3-start-training-t2v--t2av)
- [Environment Variable Declaration](#environment-variable-declaration)

## Version Description

### Reference Implementation

upstream=LTX2/packages/ltx-trainer
commit_id=28c3c73fe557666c3de176e1e50a5220152ccfca

### Change Log

2026.03.24: First support for t2v and t2av fine-tuning training of the LTX2.0 model, with support for the FSDP2 backend

---
<a id="jump0"></a>

## Prerequisites

The following model files need to be downloaded before training.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

<a id="jump0.1"></a>

### 1. Download Model Files

| Model | File | Download Address |
|------|------|----------|
| **LTX-2 Checkpoint** | `ltx-2-19b-dev.safetensors`  | [HuggingFace Hub - Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) |
| **Gemma Text Encoder** | Full model directory | [HuggingFace Hub - google/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized/) |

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
# 1. Clone MindSpeed MM
git clone https://gitcode.com/Ascend/MindSpeed-MM.git

# 2. Install MindSpeed and its dependencies (skip if already integrated)
git clone -b master https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed
cp -r mindspeed ../MindSpeed-MM/
cd ../MindSpeed-MM

# 3. Clone the LTX-2 source repository (to obtain the ltx_core module)
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2
git checkout 28c3c73fe557666c3de176e1e50a5220152ccfca

# 4. Copy the ltx_core module to MindSpeed MM
cp -r packages/ltx-core/src/ltx_core ../MindSpeed-MM/mindspeed_mm/fsdp/models/ltx2/

# 5. Install MindSpeed MM
cd ..
pip install -e .
```

---
<a id="jump2"></a>

## Dataset Preparation and Processing

Encode videos/audio into latents and text into prompt embeddings offline; the training phase reads `.precomputed/*` directly, which speeds up training and reduces online dependencies.

<a id="jump2.1"></a>

### 1. Data Format (ltx2_precomputed)

### 1.1 Dataset Data Format

**`dataset.json` JSON format example:**

```json
[
  {
    "caption": "A woman with long brown hair sits at a wooden desk, typing on a laptop.",
    "media_path": "videos/video1.mp4"
  },
  {
    "caption": "A chef in a white uniform stands in a professional kitchen, carefully plating a gourmet dish.",
    "media_path": "videos/video2.mp4"
  }
]
```

**Note:**

- `caption`: Video description text, used by the text encoder to generate the conditional embedding.
- `media_path`: Video file path; relative or absolute paths are supported.

<a id="jump2.2"></a>

### 2. Preprocessing Script (Generate .precomputed)

The preprocessing script is located in the `LTX-2/packages/ltx-trainer/scripts/` directory of the source repository. This framework relies on the source repository script for preprocessing.

### 2.1 Basic Preprocessing (Video Only, t2v)

```bash
cd /path/to/LTX-2/packages/ltx-trainer
uv run python scripts/process_dataset.py dataset.json \
    --resolution-buckets "960x544x49" \
    --model-path /path/to/ltx-2-model.safetensors \
    --text-encoder-path /path/to/gemma-model
```

### 2.2 Preprocessing with Audio (t2av)

```bash
cd /path/to/LTX-2/packages/ltx-trainer
uv run python scripts/process_dataset.py dataset.json \
    --resolution-buckets "960x544x49" \
    --model-path /path/to/ltx-2-model.safetensors \
    --text-encoder-path /path/to/gemma-model \
    --with-audio
```

**Parameter description:**

| Parameter | Description |
|------|------|
| `dataset.json` | Dataset metadata file path (positional argument) |
| `--model-path` | LTX-2 model checkpoint (.safetensors) |
| `--text-encoder-path` | Gemma text encoder directory |
| `--resolution-buckets` | Resolution bucket configuration, in the format `widthxheightxframes` |
| `--with-audio` | Enable audio processing (t2av training) |
| `--lora-trigger` | LoRA trigger word (must be included during inference) |
| `--decode` | Decode for verification (generate a video preview) |

### 2.3 Preprocessed Directory Structure

`ltx2_precomputed` reads the `.precomputed` subdirectory under `preprocessed_data_root` by default:

```text
${preprocessed_data_root}/
├── dataset.json              # Dataset metadata file
├── videos/                   # Raw video files (optional)
└── .precomputed/             # Preprocessing results (generated automatically)
    ├── latents/              # Video latent representations
    │   └── *.pt
    ├── conditions/           # Text embeddings
    │   └── *.pt
    └── audio_latents/        # Audio latent representations (for t2av training)
        └── *.pt
```

---
<a id="jump3"></a>

## Training

<a id="jump3.1"></a>

### 1. Preparation

The following paths need to be set correctly in the configuration file:

- `model.model_name_or_path`/`model.checkpoint_path`: LTX2 safetensors weight path
- `model.text_encoder_path`: Gemma text encoder directory (if a connector is needed)
- `data.dataset_param.basic_parameters.dataset_dir`: Preprocessed data root directory (containing `.precomputed/`)

And make sure that `training.plugin` contains:

- `mindspeed_mm/fsdp/models/ltx2/ltx2_fsdp2`
- `mindspeed_mm/fsdp/data/datasets/ltx2`

<a id="jump3.2"></a>

### 2. Configuration File Description

Key configuration items:

```yaml
model:
  model_name_or_path: "/path/to/ltx-2-model.safetensors"
  checkpoint_path: "/path/to/ltx-2-model.safetensors"
  text_encoder_path: "/path/to/gemma-model"

data:
  dataset_param:
    basic_parameters:
      dataset_dir: "/path/to/preprocessed/data"

training:
  plugin:
    - mindspeed_mm/fsdp/models/ltx2/ltx2_fsdp2
    - mindspeed_mm/fsdp/data/datasets/ltx2

output_dir: "outputs/my_training_run"
```

<a id="jump3.3"></a>

### 3. Start Training (t2v / t2av)

t2v (text-to-video):

```bash
bash examples/ltx2/finetune_ltx2_t2v.sh
```

t2av (text-to-audio-video):

```bash
bash examples/ltx2/finetune_ltx2_t2av.sh
```

---
<a id="jump4"></a>

## Environment Variable Declaration

| Environment Variable        | Description                                  | Value Description |
|-----------------------------|----------------------------------------------|----------|
| `TASK_QUEUE_ENABLE`         | Controls the level of the task_queue operator delivery queue optimization. | `0` Disabled; `1` Enable Level-1 optimization; `2` Enable level-2 optimization |
| `CPU_AFFINITY_CONF`         | Controls the processor affinity of CPU-side operator tasks, that is, binds tasks to cores. | `0` Disabled; `1` Coarse-grained; `2` Fine-grained |
| `HCCL_CONNECT_TIMEOUT`      | Timeout waiting time for the distributed socket connection establishment process (unit: s) | `[120, 7200]`; defaults to `120` |
| `PYTORCH_NPU_ALLOC_CONF`    | Behavior of the NPU caching allocator    | For example, `expandable_segments:True` |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy. | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. Erase existing `recordStream` marks with `eraseStream`. This mode holds weak references to tensors and does not extend tensor lifetimes.<br>`2`: Enable multi-stream memory reuse. Skip `recordStream` marks. This mode holds strong references to tensors and may extend tensor lifetimes.<br>`3`: Further optimize memory reuse based on mode `1`, so that `recordStream` marks can be erased even if a tensor is released in advance. |
