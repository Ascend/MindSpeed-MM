# MagiHuman User Guide (FSDP2)

## Contents

- [Version Notes](#version-notes)
- [Prerequisites](#prerequisites)
- [Environment Installation](#environment-installation)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
- [Training](#training)
- [Supported Features](#supported-features)
- [Weight Layout and Conversion](#weight-layout-and-conversion)
- [Environment Variable Declaration](#environment-variable-declaration)

## Version Notes

MagiHuman is a 15B single-stream audio-video diffusion DiT that packs VIDEO, AUDIO, and TEXT tokens into a single sequence
and jointly predicts the flow-matching velocity of video/audio. Its main structure includes:

- 40 single-stream Transformer layers with hidden size 5120;
- GQA attention with 40 query  heads, 8 KV heads, and head dim 128;
- The first and last 4 layers each use modality-specific parameters for VIDEO, AUDIO, and TEXT;
- Custom `BaseLinear` and `NativeMoELinear` linear layers.

This directory provides a full-parameter FSDP2 training example for MagiHuman text-to-audio-video.

Reference implementation:

- Project source code: [GAIR-NLP/daVinci-MagiHuman](https://github.com/GAIR-NLP/daVinci-MagiHuman)
- Model weights: [GAIR/daVinci-MagiHuman](https://huggingface.co/GAIR/daVinci-MagiHuman)
- Upstream commit used for the migration: `209209b7086eba2020c5439265221495a8357322`

2026.07.03: First support for MagiHuman text-to-audio-video fine-tuning and the FSDP2 backend.

## Prerequisites

### 1. Download the Model Weights

The training stage uses the MagiHuman base sharded safetensors. Only local paths are accepted at runtime, so download the weights first and then
fill in the local directory in the YAML.

```bash
MODEL_ROOT=/path/to/daVinci-MagiHuman
hf download GAIR/daVinci-MagiHuman \
  --include "base/*" \
  --local-dir "${MODEL_ROOT}"
```

After the download is complete, the weight directory is `${MODEL_ROOT}/base`. Point
`model.model_name_or_path` and `model.checkpoint_path` in the YAML to this directory.

The text encoder, VAE, and audio encoder are used only when generating the precomputed data offline. The training process does not load these
encoders. For the corresponding models and processing methods, refer to the upstream MagiHuman repository.

### 2. Prepare the Precomputed Data

Training starts from the precomputed video/audio latents and text embeddings. For the data format, see
[Dataset Preparation and Processing](#dataset-preparation-and-processing).

## Environment Installation

### 1. Environment Preparation

First complete the installation of CANN, PyTorch, TorchNPU, and
MindSpeed MM according to the [Installation Guide](../../docs/en/guides/installation/install_guide.md). The matching versions are subject to that document.

Install the current code in the root directory of the MindSpeed MM repository:

```bash
pip install -e .
```

### 2. Prepare the Upstream Inference Module

The DiT of MagiHuman uses absolute imports rooted at `inference`. Before training, place the upstream
`inference/` module of the fixed version into the model directory.

```bash
# The following commands are executed in the root directory of the MindSpeed MM repository
SOURCE_ROOT=/path/to/daVinci-MagiHuman-source

git clone https://github.com/GAIR-NLP/daVinci-MagiHuman.git "${SOURCE_ROOT}"
git -C "${SOURCE_ROOT}" checkout 209209b7086eba2020c5439265221495a8357322

cp -r "${SOURCE_ROOT}/inference" \
  mindspeed_mm/fsdp/models/magihuman/inference

sed -i '/dit_model import get_dit/d' \
  mindspeed_mm/fsdp/models/magihuman/inference/model/dit/__init__.py
```

The plugin registration stage does not import the heavy upstream dependencies in advance, but the above operations must be completed before the model is actually built. The training path builds
`DiTModel` directly instead of calling the upstream `dit_model.py::get_dit`, so that the CUDA checkpoint and distributed
initialization paths are not entered.

## Dataset Preparation and Processing

The MagiHuman data plug-in is registered as `magihuman_precomputed`. The dataset reads the clean video/audio latents
and text embeddings. `collate_fn` samples sigma, constructs the flow-matching inputs and targets, and performs
single-stream packing.

### 1. Synthetic Data

Synthetic data is used only to verify whether the data, model, backward pass, and optimizer step are connected. Explicitly change
`magihuman_dataset_custom` in the YAML as follows.

```yaml
magihuman_dataset_custom: &MAGIHUMAN_DATASET_CUSTOM_AV
  with_audio: true
  seed: 42
  synthetic: true
  synthetic_samples: 8
  synthetic_video_grid: [1, 2, 2]
  synthetic_audio_tokens: 2
  synthetic_text_tokens: 3
```

`synthetic` defaults to `false`. In the real training mode, if the data directory or a required subdirectory does not exist, the dataset
reports an error directly instead of falling back to random data.

### 2. Real Data

The precomputed directory structure is as follows:

```text
/path/to/dataset/
└── .precomputed/
    ├── latents/*.pt
    ├── audio_latents/*.pt
    └── conditions/*.pt
```

Each sample must contain the following fields:

| Subdirectory | Available Field Name | Shape | Description |
| --- | --- | --- | --- |
| `latents/` | `video_latent` or `latents` | `[Nv, 192]` | patchified video latent |
| `latents/` | `video_grid_thw` or `grid_thw` | `(T, H, W)` | Satisfies `T×H×W=Nv` |
| `audio_latents/` | `audio_latent` or `latents` | `[Na, 64]` | audio latent |
| `conditions/` | `prompt_embeds` or `text_embed` | `[Nt, 3584]` | text condition embedding |

Files in the three directories are matched by relative path. For `latent_<id>.pt`, the dataset also supports
the `condition_<id>.pt` and `audio_<id>.pt` naming schemes.

Each sample forms a single-stream sequence in the order VIDEO, AUDIO, and TEXT; multiple samples in a batch are concatenated along the token dimension.
`collate_fn` outputs `cu_seqlens` and `max_seqlen`, which keeps the sample
boundaries when multiple samples use TND variable-length attention. Only video/audio tokens participate in the flow-matching loss, and text tokens serve only as conditions.

The key data configurations in the YAML are as follows:

```yaml
magihuman_dataset_custom: &MAGIHUMAN_DATASET_CUSTOM_AV
  latents_dir: latents
  conditions_dir: conditions
  audio_latents_dir: audio_latents
  with_audio: true
  seed: 42
  timestep_sampling_mode: logit_normal
  timestep_sampling_params:
    loc: 0.0
    scale: 1.0
  synthetic: false

data:
  dataset_param:
    dataset_type: magihuman_precomputed
    preprocess_parameters: {}
    magihuman_dataset_custom: *MAGIHUMAN_DATASET_CUSTOM_AV
    basic_parameters:
      dataset_dir: /path/to/dataset/.precomputed
      dataset: magihuman_precomputed
      max_samples: 10000
  dataloader_param:
    pin_memory: true
    shuffle: false
    dataloader_mode: sampler
    drop_last: true
    sampler_type: BaseRandomBatchSampler
    num_workers: 0
    collate_param:
      model_name: magihuman
      ignore_pad_token_for_loss: false
```

`dataset_dir` can point to `.precomputed`, or to the parent directory that contains this subdirectory.

## Training

### 1. Preparations

Check the following configurations before running:

- `model.model_name_or_path` and `model.checkpoint_path` point to the local base safetensors directory.
- `data.dataset_param.basic_parameters.dataset_dir` points to the precomputed data directory.
- `training.plugin` contains both the model plugin and data plugin.

```yaml
training:
  plugin:
    - mindspeed_mm/fsdp/models/magihuman/magihuman_fsdp2
    - mindspeed_mm/fsdp/data/datasets/magihuman
```

### 2. Configuration File

The full-parameter training configuration is [magihuman_config_t2av.yaml](magihuman_config_t2av.yaml), and the main fields are as follows:

```yaml
parallel:
  fully_shard_parallel_size: auto
  fsdp_plan:
    apply_modules:
      - dit.block.layers.{*}
    param_dtype: bf16
    reduce_dtype: fp32
    num_to_forward_prefetch: 2
    num_to_backward_prefetch: 2

features:
  loss_cfg:
    loss_type: raw
  recompute: true
  recompute_plan:
    apply_modules:
      - dit.block.layers.{*}
```

`fully_shard_parallel_size: auto` sets the FSDP2 sharding group according to the total world size. The example uses
`micro_batch_size: 1` as a conservative starting point, which can be adjusted according to the input length and memory conditions. By default, the example saves only the model weights.
Remove `no_save_optim` and `no_save_rng` if you need to save the optimizer and RNG states.

### 3. Start Training

Start training with the following script:

```bash
bash examples/magihuman/finetune_magihuman_t2av.sh
```

Modify the number of devices according to the actual environment. The script starts the unified training entry
`mindspeed_mm/fsdp/train/trainer.py` through `torchrun`, and the YAML is the only positional argument.

If the training log keeps outputting iterations and no NaN/Inf appears in the loss or grad norm, the forward pass,
backward pass, and optimizer step are connected. The first iteration usually includes initialization and compilation overhead, so it may take noticeably
longer than the subsequent iterations. If the startup fails or training hangs, see [FAQs](../../docs/en/guides/troubleshooting/FAQ.md).

When trained with the above configuration on an 8-device Atlas A2 training product, with inputs of 3840 video, 126 audio, and 640 text tokens
(packed length 4606), the median steady-state step time over 5000 steps is 4634.8 ms, with 71.7 TFLOPS per device and a peak memory of
51384 MiB per device. The MFU calculated against the 280 TFLOPS peak of a single device is 25.6%. You can use
`mindspeed_mm/fsdp/tools/flops_tool/flops_magihuman.py` to recompute it for the actual hardware.

The above results depend on two NPU adaptations that are enabled by default. The fused RoPE uses `npu_rotary_mul`: the RoPE width of MagiHuman
is 96 and the `head dim` is 128, so only the first 96 dimensions are rotated while the remaining dimensions stay unchanged, and the forward pass and gradients are bit-exact before and after the fusion.
RMSNorm uses `npu_rms_norm`, with a maximum error of about 1e-6 in FP32. For the contiguous-half gated MLP, see
[Weight Layout and Conversion](#weight-layout-and-conversion).

## Supported Features

The features verified by the current example are as follows. Framework features not listed have not been verified on MagiHuman yet.

| Feature | Supported | Description |
| --- | --- | --- |
| [FSDP2](../../docs/en/features/parallel/fsdp2.md) | Yes | Sharding granularity `dit.block.layers.{*}`, `param_dtype: bf16`, `reduce_dtype: fp32` |
| Full-parameter fine-tuning | Yes | text-to-audio-video, single-stream packed sequence |
| Recomputation | Yes | `features.recompute` together with `recompute_plan` |
| Sequence packing | Yes | `collate_fn` of the dataset concatenates along the token axis, and `cu_seqlens` drives varlen attention |
| NPU fused operators | Yes | attention, RoPE, RMSNorm, enabled by default |
| Weight loading and export | Yes | DCP saving and resumable training, online loading of HF weights, export back to the upstream HF format |
| [Ulysses CP](../../docs/en/features/parallel/unaligned_ulysses_cp.md) | Yes | When enabled, DP decreases proportionally, and gradient accumulation is needed to restore the global batch |
| [LoRA fine-tuning](../../docs/en/features/training_mode/lora_finetune_fsdp2.md) | No | — |
| Tensor parallelism, Ring Attention | No | The related configuration items remain `1` |
| [ChunkLoss](../../docs/en/features/optimization/chunkloss.md) | No | — |
| [Async Activation Offload](../../docs/en/features/memory/async_activation_offload.md) | Yes | Applies to `dit.block.layers.{*}`; with 8 devices, a 100-step on/off comparison shows bitwise-identical loss/grad norm, about 838 MiB offloaded per step, and about a 3% throughput drop |

## Weight Layout and Conversion

The upstream MagiHuman checkpoint stores the `up_gate_proj.weight` of the gated MLP interleaved as
`[gate_0, linear_0, gate_1, linear_1, ...]`. By default, FSDP2 NPU training converts layers
4-39 to the contiguous-half layout `[gate..., linear...]` after loading, which avoids a stride-2 ViewCopy in each layer; layers
0-3 use GELU7 and do not participate in the conversion. The parameter names, shapes, dtypes, and `down_proj` are all unchanged.

In the interleaved layout, `swiglu7` needs `x[..., ::2]` and `x[..., 1::2]` to extract two stride-2 views. Profiling with 8 devices
shows that the 36 gated layers generate 72 ViewCopys in total per step, taking about 1767 ms, which accounts for
27.8% of the operator time and is higher than the sum of the two MatMuls. After switching to the contiguous-half layout, `swiglu7` uses `chunk(2, -1)`, the two views are
contiguous by themselves, and no copy is triggered anymore; the weights are only rearranged in place at load time, and the memory usage stays unchanged. The weights of layers 36-39 store three contiguous modality blocks in the order VIDEO, AUDIO, and
TEXT, and the conversion is performed independently for each block.

DCP is the internal training format, so no manual conversion is required when saving and restoring training checkpoints. When `training.load` points to a public HF
weight directory and `training.load_format: hf` is set, the framework selects the MagiHuman weight conversion pipeline
according to `model_id` and automatically performs the same conversion before FSDP2 sharding. When exporting externally, you must use `MagiHumanConverter` to restore the upstream interleaved
layout.

```bash
mm-convert MagiHumanConverter dcp_to_hf \
  --load_dir /path/to/dcp/iter_0000100 \
  --save_dir /path/to/exported-hf/base \
  --model_assets_dir /path/to/original/daVinci-MagiHuman/base
```

The exported 7-shard safetensors, index, keys, shapes, and dtypes are compatible with the upstream format. You can also convert the HF
base to the internal DCP in advance (for example, to use the DCP loading path uniformly).

```bash
mm-convert MagiHumanConverter hf_to_dcp \
  --hf_dir /path/to/daVinci-MagiHuman/base \
  --dcp_dir /path/to/daVinci-MagiHuman-base-dcp
```

Do not load DCP in the internal layout directly using weights in the upstream interleaved layout, or vice versa; always exchange across layouts through
`MagiHumanConverter`.

## Environment Variable Declaration

| Environment Variable | Description | Value Description |
| --- | --- | --- |
| `NON_MEGATRON` | Selects the plugin FSDP2 initialization path | Must be set to `true` |
| `HCCL_CONNECT_TIMEOUT` | Timeout for distributed connection establishment, in seconds | `1200` in the example |
| `PYTORCH_NPU_ALLOC_CONF` | NPU caching allocator configuration | `expandable_segments:True` in the example |
| `MULTI_STREAM_MEMORY_REUSE` | Multi-stream memory reuse | `2` in the example |
| `TASK_QUEUE_ENABLE` | task queue optimization level | `2` in the example |
| `CPU_AFFINITY_CONF` | CPU task core binding configuration | `1` in the example |
