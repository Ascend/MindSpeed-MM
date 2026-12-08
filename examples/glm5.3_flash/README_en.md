# GLM-5.3-Flash User Guide

<p align="left">
</p>

## Contents

- [GLM-5.3-Flash User Guide](#glm-53-flash-user-guide)
  - [Contents](#contents)
  - [Version Notes](#version-notes)
    - [Reference Implementation](#reference-implementation)
    - [Change Log](#change-log)
  - [Environment Installation](#environment-installation)
    - [1. Environment Preparation](#1-environment-preparation)
    - [2. Environment Setup](#2-environment-setup)
    - [3. Install the Matching Version of Triton-Ascend](#3-install-the-matching-version-of-triton-ascend)
    - [4. Install fla-npu](#4-install-fla-npu)
  - [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Training](#training)
    - [1. Preparations](#1-preparations)
    - [2. Parameter Configuration](#2-parameter-configuration)
    - [3. Restricted-Scenario Support](#3-restricted-scenario-support)
    - [4. Start Training](#4-start-training)
  - [Environment Variable Declaration](#environment-variable-declaration)
  - [Notes](#notes)

## Version Notes

> The current version verifies only training in the reduced-layer restricted scenario. Read [Restricted-Scenario Support](#3-restricted-scenario-support) before use.
> Support for more capabilities is being added. Stay tuned!

This document provides the example configuration of GLM-5.3-Flash in the MindSpeed-MM FSDP2 training workflow. The model implementation is located in `mindspeed_mm/fsdp/models/glm5_next`, and the training configuration and launch script are located in `examples/glm5.3_flash`.

### Reference Implementation

```shell
url=https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/main
```

### Change Log

2026.08.27: First support for the GLM-5.3-Flash model

2026.10.20: The KDA Triton operator library was switched to the master branch of the official triton-ascend-kernels repository.

---
<a id="jump1"></a>

## Environment Installation

<a id="jump1.1"></a>

### 1. Environment Preparation

[The accompanying environment version is recommended for model development.]

For Ascend software installation, see the [Installation Guide](../../docs/en/guides/installation/install_guide.md).

The recommended environment versions are as follows:

| Component | Recommended Version |
|------|----------|
| Python | 3.12 |
| torch | 2.10.0|
| TorchNPU |2.10.0.post4 or later |
| CANN | 9.1.0 or later |

<a id="jump1.2"></a>

### 2. Environment Setup

Clone the MindSpeed MM repository and go to the root directory of the repository:

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
bash scripts/install.sh --msbranch master
# Adjust some dependency libraries:
pip uninstall -y torchaudio
cd ..
```

Install the basic dependencies:

```bash
# Install the transformers library
pip install transformers==5.16.1
pip install tiktoken==0.12.0
```

### 3. Install the Matching Version of Triton-Ascend

The Kimi Delta Attention (KDA) and other linear attention fused operators of GLM-5.3-Flash are implemented based on Triton. In the Ascend environment, the matching version of Triton-Ascend must be installed.
See the "[Installing Triton-Ascend via pip](https://triton-ascend.readthedocs.io/en/latest/installation_guide.html#piptriton-ascend)" section in the *Triton-Ascend* documentation to obtain the installation command for the matching version of Triton-Ascend.

```shell
# For reference only; the commands in the documentation prevail
pip install triton-ascend==3.2.2 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

The KDA operator implementation depends on the `triton-ascend-kernels` operator library (`chunk_kda` in `modeling_glm5_next.py` comes from this package). The installation steps are as follows:

```shell
# Clone the triton-ascend-kernels repository
git clone https://gitcode.com/Ascend/triton-ascend-kernels.git
cd triton-ascend-kernels

# Install
pip install -e . --no-build-isolation --no-deps
cd ..
```

### 4. Install fla-npu

The GLM-5.3-Flash adaptation includes an AscendC KDA wrapper, so fla-npu must be installed to ensure that the related modules can be imported properly.

Clone the flash-linear-attention-npu repository, go to the root directory of the repository, and switch to the corresponding commit:

```bash
git clone https://github.com/flashserve/flash-linear-attention-npu
cd flash-linear-attention-npu
git checkout dc1113e2e9f2
```

See the README in [flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/main/README.md) for installation steps. For a complete fla build, refer to the content of "one-click source build and wheel generation".

```bash
# fla requires gawk
python -m pip install -r requirements.txt
# Check that the build environment meets the requirements; resolve any problems if not
python scripts/check_npu_env.py
# For Atlas A2 training products, Atlas A3 training products, and Ascend 950PR&950DT products, set FLA_NPU_SOC to ascend910b, ascend910_93, and ascend950, respectively
FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py
# Install after a successful build
./build_out/*.run
pip install --force-reinstall --no-cache-dir --no-deps ./dist/*.whl
cd ..
```

Check whether fla-npu is installed successfully after the installation:

```bash
pip list | grep fla
```

---
<a id="jump2"></a>

## Dataset Preparation and Processing

- Training with a **real dataset**: see [Building Data for VL Models · Using a Real Dataset](../../docs/en/features/data/building_data_for_VLModel.md#real-data) (download COCO2017 → download the LLaVA-Instruct-150K annotations → run the conversion script to generate `mllm_format_llava_instruct_data.json`).
- Functional/performance testing with **mock data**: see [Building Data for VL Models · Using Mock Data](../../docs/en/features/data/building_data_for_VLModel.md#mock-data).

## Training

<a id="jump3.1"></a>

### 1. Preparations

Download the GLM-5.3-Flash model files from Hugging Face to a local directory, and point `HF_MODEL_LOAD_PATH` in the configuration file `examples/glm5.3_flash/glm5.3_next_config.yaml` to this directory:

```yaml
data:
  dataset_param:
    preprocess_parameters:
      model_name_or_path: &HF_MODEL_LOAD_PATH /path/to/GLM-5.3-Flash

model:
  model_name_or_path: *HF_MODEL_LOAD_PATH
```

**Note**: The repository already contains the model implementation files adapted for MindSpeed MM FSDP2.

```text
mindspeed_mm/fsdp/models/glm5_next/configuration_glm5_next.py
mindspeed_mm/fsdp/models/glm5_next/modeling_glm5_next.py
mindspeed_mm/fsdp/models/glm5_next/video_processing_glm5_next.py
```

Do not overwrite the above files directly with the Python files of the same name from the model repository. If you need to synchronize the upstream model code, first keep the adaptation logic such as FSDP2, KDA, DSA, EP, and ChunkLoss in this repository.

To load existing weights or resume training, modify `training.load`:

```yaml
training:
  load: /path/to/GLM-5.3-Flash
```

If you do not load weights (random initialization for a functional test), comment out the entire `load` line and set `load_rank0_and_broadcast` to `false`.

<a id="jump3.2"></a>

### 2. Parameter Configuration

The following configuration items are set in `examples/glm5.3_flash/glm53_flash_config.yaml`.

| Configuration Item | Configuration Path | Parameter Description | Adjustment Description |
|--------|----------|----------|----------|
| `expert_parallel_size` | `parallel` | Expert parallelism (EP) size | Not enabled when the value is 1; applies to MoE models only. |
| `kda_implementation` | `model` | KDA implementation | `ascendc`/`triton`/`eager` |
| `causal_conv1d_implementation` | `model` | KDA short-conv implementation | `ascendc`/`triton`/`eager` |
| `dsa_implementation` | `model` | DSA implementation | `dense`/`sfa`/`masked_fa` |
| `indexer_implementation` | `model` | DSA Indexer implementation | `eager`/`triton`/`lightning_indexer_v2`/`key_pool_v2` |
| `use_ascend_mhc` | `model` | Fused mHC Pre/Post | Can be enabled explicitly, or enabled automatically by the mHC Pre replay configuration. |
| `recompute` | `features` | Recomputation switch | When enabled, the memory usage is reduced. |
| `enable_activation_offload` | `features` | Switch for asynchronously offloading activations to host-side memory | When enabled, device memory usage is reduced. `apply_modules` specifies the modules for which this feature is enabled. |
| `enable_chunk_loss` | `features` | Chunk loss switch | Enabled by default; must be used together with `chunkloss_plan`. |

[Data Directory Configuration]

Modify the data paths in `glm53_flash_config.yaml` according to the actual situation:

```yaml
data:
  dataset_param:
    basic_parameters:
      dataset_dir: /home/user/data/
      dataset: mllm_format_llava_instruct_data.json
```

[Model Saving/Loading Configuration]

Configure the `training` parameters according to the actual situation, including the save path, the save interval, and the resumable training path:

```yaml
training:
  load: /path/to/load_ckpt
  save: /path/to/save_ckpt
  save_interval: 1000
  save_format: dcp
```

[EP Configuration]

Configure `expert_parallel_size` in `glm53_flash_config.yaml` according to actual requirements (EP is not enabled when the value is 1).

[Performance Optimization Configuration]

- Recomputation
  - Configure it in `features.recompute`: `true` enables it and `false` disables it.
  - When enabled, the memory usage is reduced.
- [chunkloss](../../docs/en/features/optimization/chunkloss.md)
  - Configure it in `features.enable_chunk_loss`: `true` enables it and `false` disables it.
  - `features.chunkloss_plan.chunk_size` means that, when the loss is computed, the sequence dimension is split into small chunks of `chunk_size` for computation.
  - When enabled, it greatly reduces memory spikes during loss computation and lowers overall memory usage.
- [async activation offload](../../docs/en/features/memory/async_activation_offload.md)
  - Configure it in `features.enable_activation_offload`: `true` enables it and `false` disables it.
  - When enabled, the activations at the recomputation entry are asynchronously offloaded to the host side, which further reduces memory usage when recomputation is enabled.

[Single-Node Running Configuration]

The launch script is configured for a single node with 16 devices by default:

```shell
NPUS_PER_NODE=16
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
```

To change to another number of devices, adjust `NPUS_PER_NODE`, `parallel.expert_parallel_size`, and the related parallel configurations accordingly.

<a id="jump3.3"></a>

### 3. Restricted-Scenario Support

The scenarios verified in the current version are as follows. Additional capabilities are being added.

- **Reduced-layer training**: Training is verified based on the model configuration with reduced layers and reduced experts.
  - Adjust the number of layers: Modify the `num_hidden_layers` field in `config.json` under the model configuration path. When reducing layers, adjust fields such as `mlp_layer_types`, `layer_types`, `indexer_types`, `linear_attn_config.kda_layers`, and `linear_attn_config.full_attn_layers` accordingly. It is recommended to keep at least 4 layers, including the KDA+DSA structure.
  - Adjust the number of experts: Modify the `num_experts` field in `config.json`. Note that it must be adjusted together with `expert_parallel_size` in `glm5.3_flash_config.yaml` (the number of experts must be divisible by the EP size).
  - Reference configuration: Currently, `num_hidden_layers=4` and `num_experts=288` can be configured.
- **Sequence length**: When `mbs=1`, sequence lengths of 16k and below are supported.
- **ep**: When the number of experts is not reduced, EP must be enabled to avoid OOM.

<a id="jump3.4"></a>

### 4. Start Training

After the environment, model path, and data path are configured, run:

```shell
cd MindSpeed-MM
bash examples/glm5.3_flash/finetune_glm53_flash.sh
```

Training logs are written to `logs/train_${logfile}.log` by default, and the average step time and samples per second are collected after the script ends.

---
<a id="jump4"></a>

## Environment Variable Declaration

| Environment Variable | Description | Value Description |
|----------|------|----------|
| `ASCEND_LAUNCH_BLOCKING` | Debugging switch for synchronous NPU operator execution | `0` by default |
| `TASK_QUEUE_ENABLE`           | Controls the level of the task_queue operator delivery queue optimization.                                    | `0`: Disable<br>`1`: Enable level-1 optimization.<br>`2`: Enable level-2 optimization.                                              |
| `CPU_AFFINITY_CONF`           | Controls the processor affinity of CPU-side operator tasks, that is, binds tasks to cores.                                    | Set to `0` or not set: Core binding is not enabled.<br>`1`: Enable coarse-grained core binding.<br>`2`: Enable fine-grained core binding.                                     |
| `HCCL_CONNECT_TIMEOUT`        | Limits the timeout interval of the socket connection establishment process between different devices.                                  | Must be configured as an integer in the range `[120,7200]`. The default value is `120`, in `s`.                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | Controls the behavior of the caching allocator.                                                          | `expandable_segments:<value>`: Enables the expandable segments feature of the memory pool, that is, the virtual memory feature.                                            |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy. | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. The existing `recordStream` marker is erased through `eraseStream`. This mode holds weak references to tensors and does not prolong their lifetime.<br>`2`: Enable multi-stream memory reuse. The `recordStream` marker is skipped. This mode holds strong references to tensors and may prolong their lifetime.<br>`3`: Further optimizes memory reuse based on mode `1`, so that the `recordStream` marker can be erased even if a tensor is released in advance. |
| `TRITON_ALWAYS_COMPILE`       | Controls whether Triton operators are always recompiled. | `0`: Do not recompile when the compilation cache is hit.<br>`1`: Force recompilation on every run (generally used for operator debugging). |

---

<a id="jump5"></a>

## Notes

1. The CANN path in the launch script is a sample environment path and must be changed to the actual path on the current machine before use.
2. The default configuration uses single-node training with 16 devices. Check `npu-smi info` before running to avoid interfering with other users' jobs.
3. `sfa` uses `torch_npu.npu_sparse_flash_attention`, and `masked_fa` uses `torch_npu.npu_fusion_attention` with uint8 mask support. You can also configure `dense` for functional verification.
