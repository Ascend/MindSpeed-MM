# MiniMax-M3-VL User Guide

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
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Parameter Configuration](#2-parameter-configuration)
  - [Start Fine-Tuning](#3-start-fine-tuning)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

```shell
url=https://huggingface.co/MiniMaxAI/MiniMax-M3
transformers_version=v5.12.0
```

### Change Log

2026.07.17: First support for the MiniMax-M3-VL model

---
<a id="jump1"></a>

## Environment Installation

<a id="jump1.1"></a>

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](https://gitcode.com/Ascend/MindSpeed-MM/blob/master/docs/en/guides/installation/install_guide.md).

Python 3.10, PyTorch 2.7.1, TorchNPU 2.7.1, and Transformers 5.12.0 are recommended.

<a id="jump1.2"></a>

### 2. Environment Setup

Clone the MindSpeed MM repository and go to the root directory of the repository:

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
```

Run the following command to install:

```bash
bash scripts/install.sh --msbranch master && pip install "transformers==5.12.0"
```

If you need to use `minimax_m3_msa`, you also need to install the `cann_ops_transformer` that matches the current CANN version and contains the MiniMax Sparse Attention operators. The default `flash_attention_2` does not depend on this component.

---
<a id="jump2"></a>

## Weight Download and Conversion

<a id="jump2.1"></a>

### 1. Weight Download

Download the [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) model weights from Hugging Face and save them to a local directory, for example, `ckpt/hf_path/MiniMax-M3`.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, you can download from a trusted mirror. Pay attention to verifying the correctness and security of the files.

<a id="jump2.2"></a>

### 2. Weight Loading

The NPU MoE implementation of MiniMax-M3-VL uses fused gate/up weights and stacked expert weights. Before loading DCP weights, you need to complete weight conversion with the dedicated converter.

```bash
mm-convert MiniMaxM3Converter hf_to_dcp \
  --hf_dir ckpt/hf_path/MiniMax-M3 \
  --dcp_dir ckpt/dcp_path/MiniMax-M3-dcp
```

The converted directory structure is as follows:

```text
MiniMax-M3-dcp
├── release
└── latest_checkpointed_iteration.txt
```

Configure the original Hugging Face directory and the converted DCP directory in `minimax_m3_config.yaml`:

```yaml
data:
  dataset_param:
    preprocess_parameters:
      model_name_or_path: ./ckpt/hf_path/MiniMax-M3

model:
  model_name_or_path: ./ckpt/hf_path/MiniMax-M3

training:
  init_model_with_meta_device: true
  load: ./ckpt/dcp_path/MiniMax-M3-dcp
  load_format: dcp
```

<a id="jump2.3"></a>

### 3. Weight Saving

Use `training.save` and `training.save_interval` to configure the checkpoint save directory and interval. Currently, `MiniMaxM3Converter` does not support `dcp_to_hf`; save training checkpoints in DCP format and resume training from them.

---
<a id="jump3"></a>

## Dataset Preparation and Processing

- Training with a real dataset: see [Building Data for VL Models · Using a Real Dataset](../../docs/en/features/data/building_data_for_VLModel.md#real-data).
- Images and videos use the `<image>` and `<video>` placeholders respectively, which correspond one-to-one to the `images` and `videos` fields; relative paths are resolved with `dataset_dir` as the root directory.

## Fine-Tuning

<a id="jump4.1"></a>

### 1. Preparation

Before configuring the scripts, complete **environment installation**, **weight download and conversion**, and **dataset preparation and processing**.

<a id="jump4.2"></a>

### 2. Parameter Configuration

[Data Directory Configuration]

Modify `model_name_or_path`, `dataset_dir`, `dataset`, and `cache_dir` in `minimax_m3_config.yaml` according to the actual situation. During multi-node training, do not let different nodes write to the same data cache directory at the same time.

[Module Freezing Configuration]

Configure the modules to freeze in `model.freeze`. The example freezes `model.vision_tower` by default. Delete this item if you need full-parameter fine-tuning.

[Model Saving/Loading Configuration]

Configure `load`, `load_format`, `save`, and `save_interval` in `training`. The MiniMax-M3 model is large, so it is recommended to enable `init_model_with_meta_device` and load DCP weights.

[EP Configuration]

Set the EP size through `parallel.expert_parallel_size`, and select `alltoall`, `allgather`, or `mc2` in `parallel.ep_plan.dispatcher`. The example keeps the NPU MoE fusion path of M3.

```yaml
parallel:
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    dispatcher: alltoall
    use_npu_fused_ops: true
```

[Attention Configuration]

`model.attn_implementation` supports `eager`, `sdpa`, `flash_attention_2`, and `minimax_m3_msa`. NPU training uses `flash_attention_2` by default. `minimax_m3_msa` replaces only the sparse text layers, while the vision layers and dense text layers still use Flash Attention.

[MoE Aux Loss Configuration]

Configure the router auxiliary loss coefficient through `features.loss_cfg.router_aux_loss_coef`. The default value is `0.0`, which means the loss is not computed.

[Performance Optimization Configuration]

- Recomputation: enabled through `features.recompute`, and the scope is specified by `features.recompute_plan.apply_modules`.
- [ChunkLoss](../../docs/en/features/optimization/chunkloss.md): enabled through `features.enable_chunk_loss`, which lowers the memory peak of the LM Head loss for long sequences.
- [Activation Offload](../../docs/en/features/memory/async_activation_offload.md): enabled through `features.enable_activation_offload`, which asynchronously offloads checkpoint activations to the host.
- Op Replay: caches the forward outputs of specified operators in non-reentrant recomputation, reducing repeated computation in the backward pass.

The 8K optimization configuration `minimax_m3_vl_fsdp2_perf_8card.yaml` caches only `npu.npu_fusion_attention.default` and sets `capacity_mb: 256`. Do not add `aten.matmul.default` to the entire `self_attn` scope directly, because the FP32 score tensor of the M3 Sparse Indexer grows with the square of the sequence length, which introduces significant host/device transfer overhead.

[Single-Node Running Configuration]

For single-device debugging, set `expert_parallel_size` and `NPUS_PER_NODE` to `1`. Single-node multi-device runs use 8 processes by default, which can be overridden by environment variables.

[Multi-Node Running Configuration]

During multi-node training, all nodes use the same configuration and set `MASTER_ADDR`, `MASTER_PORT`, `NNODES`, `NODE_RANK`, and `NPUS_PER_NODE` separately.

---
<a id="jump4.3"></a>

### 3. Start Fine-Tuning

After modifying the model, weight, and data paths in `minimax_m3_config.yaml`, run:

```bash
CONFIG_PATH=examples/minimax_m3_vl/minimax_m3_config.yaml \
NPUS_PER_NODE=8 \
bash examples/minimax_m3_vl/finetune_minimax_m3.sh
```

<a id="jump10"></a>

## Environment Variable Declaration

| Environment Variable | Description | Value Description |
| --- | --- | --- |
| `TASK_QUEUE_ENABLE` | Task queue operator delivery queue optimization | `0`: Disabled; `1`: Enabled |
| `CPU_AFFINITY_CONF` | CPU affinity configuration | `0`: Disabled; `1`: Enable coarse-grained core binding; `2`: Enable fine-grained core binding |
| `HCCL_CONNECT_TIMEOUT` | HCCL connection establishment timeout | Defaults to `1200` seconds |
| `PYTORCH_NPU_ALLOC_CONF` | NPU caching allocator configuration | Defaults to `expandable_segments:True` |
| `MULTI_STREAM_MEMORY_REUSE` | Multi-stream memory reuse level | Defaults to `2` |
| `MM_FORCE_EP_BALANCE` | Force balanced EP routing during debugging | Defaults to `0`; it must remain disabled for formal training |
| `ASCEND_RT_VISIBLE_DEVICES` | Limits the NPUs visible to training processes | Set according to the actual device IDs |
| `NPUS_PER_NODE` | Number of training processes on a single node | Defaults to `8` |

---
<a id="jump11"></a>

## Notes

1. `tensor_parallel_size` must currently be set to `1`; the example does not enable Ring Attention or Ulysses CP yet.
2. The MiniMax-M3-VL model plugin and the Hugging Face dataset plugin in `training.plugin` must not be deleted.
3. `MM_FORCE_EP_BALANCE=1` overrides the actual router output; it is only for communication debugging and must not be used for formal training.
4. `capacity_mb` is the on-chip memory swap budget shared by Op Replay and activation offload; it needs to be re-tuned after the sequence length, micro batch size, parallel strategy, or operator allowlist changes.
