# LTX2.3 User Guide (FSDP2)

LTX-2.3 is a 22B audio-video generation model from Lightricks. This directory provides a full fine-tuning example based on the MindSpeed MM FSDP2 backend, currently supporting text-to-video (t2v) and text-to-audio-video (t2av).

## Contents

- [Version Description](#version-description)
  - [Reference Implementation](#reference-implementation)
  - [Change Log](#change-log)
- [Task Support List](#task-support-list)
- [Prerequisites](#prerequisites)
  - [Download Model Files](#1-download-model-files)
- [Environment Installation](#environment-installation)
  - [Environment Preparation](#1-environment-preparation)
  - [Environment Setup](#2-environment-setup)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Data Format](#1-data-format)
  - [Preprocess Data](#2-preprocess-data)
  - [Preprocessed Directory Structure](#3-preprocessed-directory-structure)
- [Training](#training)
  - [Preparation](#1-preparation)
  - [Start Training](#2-start-training)
- [Environment Variable Declaration](#environment-variable-declaration)
- [FAQs](#faqs)

## Version Description

### Reference Implementation

[LTX-2.3 Source Repository]

```text
url=https://github.com/Lightricks/LTX-2.git
commit_id=d6053703e00195bc668cbd1d5eda9dc0b2e7b74a
```

[Migration to MindSpeed MM]

```text
model_adapter_commit=c416a023085020df2b37dbef2cf75b72b66fb789
training_example_commit=f5efe355c06efcae1ed048a5d2fe3c8d5d51464f
```

The open-source MindSpeed MM repository does not include the upstream `ltx_core` and `ltx_trainer` code of LTX-2.3. Before training, copy these two directories from the LTX-2 source repository at the specified version above into the MM repository. During training, the code is loaded from the copied directories.

### Change Log

2026.07.16: First support for t2v and t2av full fine-tuning training of the LTX-2.3 (22B) model, using the FSDP2 backend.

## Task Support List

| Model | Model Scale | t2v Full Fine-Tuning | t2av Full Fine-Tuning |
|------|:--------:|:------------:|:-------------:|
| LTX-2.3 | 22B | ✔ | ✔ |

> The current example covers training only and does not include inference or the LoRA training workflow.

## Prerequisites

LTX-2.3 base checkpoints need to be prepared before training. Data preprocessing also requires the Gemma text encoder.

> [!NOTE]
>
> If you cannot access Hugging Face properly, it is recommended to obtain the corresponding files from ModelScope, and to confirm the source and integrity of the downloaded files.

### 1. Download Model Files

| Model | File or Directory | Purpose | Download Address |
|------|------|------|------|
| **LTX-2.3 Base Checkpoint** | `ltx-2.3-22b-dev.safetensors` | MM training and data preprocessing | [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) |
| **Gemma 3 Text Encoder** | Full model directory | Generate text embeddings during data preprocessing | [google/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) |

In MM training, the embedding connector is loaded from the LTX-2.3 checkpoint; the Gemma directory is used only when processing captions offline. The spatial/temporal upsamplers and the distilled LoRA are not required files for this training workflow.

## Environment Installation

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For the Ascend driver, CANN, PyTorch, TorchNPU, and MindSpeed installation, see the [MindSpeed MM Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/en/guides/installation/install_guide.md). The PyTorch, TorchNPU, and CANN versions must match each other.

```bash
conda activate <your_conda_env>
source <CANN_INSTALL_PATH>/set_env.sh
```

Replace `<your_conda_env>` and `<CANN_INSTALL_PATH>` with the actual environment name and CANN installation path. Preprocessing depends on the LTX-2 source repository, so `uv` must be installed. The training environment also needs the dependencies completed according to the upstream `packages/ltx-core/pyproject.toml` and `packages/ltx-trainer/pyproject.toml`, and they must be compatible with the NPU software stack. Do not directly replace the installed `torch_npu` with the upstream CUDA environment.

### 2. Environment Setup

Clone the two repositories and install MindSpeed MM. The following commands assume that both repositories are located in the same parent directory.

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
git clone https://github.com/Lightricks/LTX-2.git
```

Obtain the code matching this example from the LTX-2 source repository; for other directory layouts, adjust the copy commands accordingly.

```bash
cd LTX-2
git checkout d6053703e00195bc668cbd1d5eda9dc0b2e7b74a

# Prepare the preprocessing environment in the LTX-2 source repository root directory
uv sync --frozen

# Copy the upstream modules required for training to MindSpeed MM
cd ../MindSpeed-MM
pip install -e .
mkdir -p mindspeed_mm/fsdp/models/ltx2_3/vendor
cp -r ../LTX-2/packages/ltx-core/src/ltx_core \
  mindspeed_mm/fsdp/models/ltx2_3/
cp -r ../LTX-2/packages/ltx-trainer/src/ltx_trainer \
  mindspeed_mm/fsdp/models/ltx2_3/vendor/
```

If an old copy already exists in the target directory, first confirm that its content is consistent with the specified LTX-2 commit, to avoid mixing different versions of the upstream code. After copying, `mindspeed_mm/fsdp/models/ltx2_3/ltx_core` and `mindspeed_mm/fsdp/models/ltx2_3/vendor/ltx_trainer` should exist. These two directories are not included in the version control of the MindSpeed MM open-source repository. After re-cloning the repository or cleaning the workspace, the copy steps need to be performed again.

## Dataset Preparation and Processing

The training phase reads offline-generated video latents, audio latents, and text embeddings, and does not read raw videos directly. The data preprocessing script still uses `packages/ltx-trainer/scripts/process_dataset.py` from the LTX-2 source repository.

### 1. Data Format

The dataset metadata can be JSON, JSONL, or CSV. The following takes JSON as an example. `media_path` can be a path relative to `dataset.json` or an absolute path.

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

Field description:

- `caption`: The text description used by the Gemma text encoder to generate the conditional embedding.
- `media_path`: The path of the target video or image. For t2av training, the video must contain a readable audio track.

### 2. Preprocess Data

Assume that the dataset directory is `/path/to/dataset` and the source repository directory is `/path/to/LTX-2`. First prepare the data directory.

```text
/path/to/dataset/
├── dataset.json
└── videos/
    ├── video1.mp4
    └── video2.mp4
```

#### 2.1 t2v Preprocessing

```bash
cd /path/to/LTX-2/packages/ltx-trainer

uv run python scripts/process_dataset.py /path/to/dataset/dataset.json \
    --resolution-buckets "960x544x49" \
    --model-path /path/to/LTX-2.3/ltx-2.3-22b-dev.safetensors \
    --text-encoder-path /path/to/gemma-3-12b-it-qat-q4_0-unquantized
```

#### 2.2 t2av Preprocessing

Add `--with-audio` to the t2v command.

```bash
cd /path/to/LTX-2/packages/ltx-trainer

uv run python scripts/process_dataset.py /path/to/dataset/dataset.json \
    --resolution-buckets "960x544x49" \
    --model-path /path/to/LTX-2.3/ltx-2.3-22b-dev.safetensors \
    --text-encoder-path /path/to/gemma-3-12b-it-qat-q4_0-unquantized \
    --with-audio
```

Common parameters:

| Parameter | Description |
|------|------|
| `--resolution-buckets` | Resolution buckets in the format `widthxheightxframes`; multiple buckets are separated by `;` |
| `--model-path` | LTX-2.3 `.safetensors` checkpoint |
| `--text-encoder-path` | Gemma text encoder directory |
| `--with-audio` | Generate `audio_latents` for t2av training |
| `--output-dir` | Specify the preprocessing output directory; by default the results are written to `.precomputed` under the dataset directory |
| `--decode` | Decode the latents after preprocessing, making it easy to check the videos and audio |
| `--overwrite` | Force regeneration of the results when a new model, resolution, or text encoder is used |

Resolution buckets must satisfy the constraints of the LTX VAE: the width and height are integer multiples of 32, and the frame count satisfies `frames % 8 == 1`. For example, `960x544x49` is valid. When multiple resolution buckets are used, the training batch size must be kept at 1; the `micro_batch_size` in the current example is already set to `1`.

### 3. Preprocessed Directory Structure

By default, `process_dataset.py` generates the following directory:

```text
/path/to/dataset/
├── dataset.json
├── videos/
└── .precomputed/
    ├── latents/              # Video latents, required by both t2v and t2av
    │   └── videos/*.pt
    ├── conditions/           # Text conditional embeddings and attention masks
    │   └── videos/*.pt
    └── audio_latents/        # Required only for t2av
        └── videos/*.pt
```

The `.pt` files in each directory must correspond one-to-one along the same relative paths. `conditions/*.pt` contains at least `video_prompt_embeds` and `prompt_attention_mask`; audio training additionally requires a valid `audio_prompt_embeds`. If `data.dataset_param.basic_parameters.dataset_dir` points to the dataset root directory, MM automatically discovers the `.precomputed` inside it; it can also point directly to the `.precomputed` directory.

## Training

### 1. Preparation

After completing the environment, model, and data preparation, select the corresponding YAML file and modify the following parameters in the repository root directory according to the actual situation.

- `data.dataset_param.basic_parameters.dataset_dir`: The preprocessed data root directory or the `.precomputed` directory.
- `model.model_name_or_path`: The LTX-2.3 model directory or checkpoint path.
- `model.checkpoint_path`: The path of `ltx-2.3-22b-dev.safetensors`.
- `training.load`: The path of the base checkpoint loaded initially.
- `training.save`: The training output directory; the example defaults to an empty string, so it is recommended to change it to an actual writable path for formal training.
- `parallel`: Adjust the parallel parameters according to the actual number of NPUs and the cluster topology.

The two configuration files correspond to:

| Configuration File | Training Task | `with_audio` | Default Number of NPUs |
|------|------|:------:|:------:|
| `examples/ltx2_3/ltx2_3_t2v.yaml` | Text-to-video | `false` | 8 |
| `examples/ltx2_3/ltx2_3_t2av.yaml` | Text-to-audio-video | `true` | 16 |

### 2. Start Training

First go to the MindSpeed MM repository root directory and load the environment:

```bash
cd /path/to/MindSpeed-MM
conda activate <your_conda_env>
source <CANN_INSTALL_PATH>/set_env.sh
```

#### t2v

8 devices on a single node by default:

```bash
bash examples/ltx2_3/finetune_ltx2_3_t2v.sh
```

#### t2av

16 devices on a single node by default:

```bash
bash examples/ltx2_3/finetune_ltx2_3_t2av.sh
```

`NPUS_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` in the script can all be overridden through environment variables. For example, start t2v with 8 devices on a single node:

```bash
NPUS_PER_NODE=8 NNODES=1 NODE_RANK=0 \
  bash examples/ltx2_3/finetune_ltx2_3_t2v.sh
```

Training logs are saved in the `logs/` directory under the current directory, and the script reports the average iteration time and samples/s after training ends. For multi-node training, ensure that all nodes can access the same model and `.precomputed` paths, and set the correct `NODE_RANK` for each node.

## Environment Variable Declaration

The launch script sets the following environment variables by default:

| Environment Variable | Description | Value in This Example |
|------|------|------|
| `NON_MEGATRON` | Use the non-Megatron training path | `true` |
| `TASK_QUEUE_ENABLE` | Level of the task queue operator delivery queue optimization | `2` |
| `CPU_AFFINITY_CONF` | Core binding for CPU-side operator tasks | `1` |
| `HCCL_CONNECT_TIMEOUT` | Timeout for distributed socket connection establishment, in seconds | `1200` |
| `PYTORCH_NPU_ALLOC_CONF` | NPU caching allocator configuration | `expandable_segments:True` |
| `MULTI_STREAM_MEMORY_REUSE` | Multi-stream memory reuse switch or level | `2` |
| `NPUS_PER_NODE` | Number of NPUs participating in training on each node | `8` for t2v, `16` for t2av |
| `NNODES` | Number of nodes | `1` |
| `NODE_RANK` | Index of the current node, starting from `0` | `0` |

## FAQs

1. **`ltx_core` or `ltx_trainer` cannot be found**: Confirm that `ltx_core` and `ltx_trainer` have been copied from the specified LTX-2 commit, that `mindspeed_mm/fsdp/models/ltx2_3/ltx_core` and `mindspeed_mm/fsdp/models/ltx2_3/vendor/ltx_trainer` exist in the current MM repository, and that training is started from the MM repository root directory.
2. **`audio_latents` is reported missing or the sample count is inconsistent**: The t2av configuration requires that every `latents/*.pt` has a corresponding `audio_latents/*.pt`; run the preprocessing command with `--with-audio` again.
3. **A batch shape mismatch occurs**: Samples in the same batch must have the same latent shape. When multiple resolution buckets are used, keep `micro_batch_size` at 1 and make sure the frame count and resolution buckets are valid.
4. **Training starts but no weights are output**: Check `training.save` in the YAML file; in the current example it is `""`, so training checkpoints are saved only after it is changed to an actual output directory.
5. **Multi-node startup fails**: Check the CANN environment, `MASTER_ADDR`/`MASTER_PORT`, `NODE_RANK`, and the model/data paths of all nodes, and confirm that the port is reachable.
