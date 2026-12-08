# Kimi-K3 User Guide

<p align="left">
</p>

## Contents

- [Kimi-K3 User Guide](#kimi-k3-user-guide)
  - [Contents](#contents)
  - [Version Notes](#version-notes)
    - [Reference Implementation](#reference-implementation)
    - [Change Log](#change-log)
  - [Environment Installation](#environment-installation)
    - [1. Environment Preparation](#1-environment-preparation)
    - [2. Environment Setup](#2-environment-setup)
    - [3. Install the Matching Version of Triton-Ascend](#3-install-the-matching-version-of-triton-ascend)
    - [4. Install fla-npu for AscendC Adaptation](#4-install-fla-npu-for-ascendc-adaptation)
    - [5. Install ops-nn for the AscendC Version of SituGLU](#5-install-ops-nn-for-the-ascendc-version-of-situglu)
    - [6. Install ops-transformer for the AscendC Version of attn\_res](#6-install-ops-transformer-for-the-ascendc-version-of-attn_res)
    - [7. Install MindSpeed-Ops to Support the Triton Version of causal conv1d](#7-install-mindspeed-ops-to-support-the-triton-version-of-causal-conv1d)
  - [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Training](#training)
    - [1. Preparations](#1-preparations)
    - [2. Parameter Configuration](#2-parameter-configuration)
    - [3. Restricted-Scenario Support](#3-restricted-scenario-support)
    - [4. Start Training](#4-start-training)
    - [5. Generic MTP Configuration](#5-generic-mtp-configuration)
  - [Environment Variable Declaration](#environment-variable-declaration)
  - [Notes](#notes)

## Version Notes

> The current version supports only training in restricted scenarios with reduced layers. Read [Restricted-Scenario Support](#3-restricted-scenario-support) before use.
> Support for more capabilities is being added. Stay tuned!

### Reference Implementation

```shell
url=https://huggingface.co/moonshotai/Kimi-K3/tree/main
```

### Change Log

2026.07.26: First support for the Kimi-K3 model

2026.08.27: Added support for the SituGLU and `attn_res` AscendC fused operators and the corresponding installation instructions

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

Run the following commands for one-click installation:

```bash
bash scripts/install.sh --msbranch master
python -m pip install --upgrade --no-deps torch-npu==2.10.0.post6
python -m pip install tiktoken==0.12.0 transformers==4.56.2
```

Note: CANN 9.2.0 or later is recommended. With it, the environment dependencies in sections 5 and 6 do not need to be installed.

### 3. Install the Matching Version of Triton-Ascend

The Kimi Delta Attention (KDA) and other linear attention fused operators of Kimi-K3 are implemented based on Triton. In the Ascend environment, the matching version of Triton-Ascend must be installed. See the "[Installing Triton-Ascend via pip](https://triton-ascend.readthedocs.io/en/latest/installation_guide.html#piptriton-ascend)" section in the *Triton-Ascend* documentation to obtain the installation command for the matching version.

The KDA operator implementation depends on the `triton-ascend-kernels` operator library (`chunk_kda` in `modeling_kimi_linear.py` comes from this package). The installation steps are as follows:

```shell
# Clone the triton-ascend-kernels repository
git clone https://gitcode.com/Ascend/triton-ascend-kernels.git
cd triton-ascend-kernels

# Install
pip install -e . --no-build-isolation --no-deps
```

### 4. Install fla-npu for AscendC Adaptation

The KDA short-conv operator (`causal_conv1d_implementation: ascendc`) and the KDA operator (`kimi_delta_attention: ascendc`) of Kimi-K3 are implemented based on the AscendC fused operators of fla-npu, so fla-npu must be installed. The fla-npu commit pinned in this document supports Atlas A2 training products, Atlas A3 training products, and Ascend 950PR&950DT products. When building the wheel, select the SoC according to the target chip: use `ascend910b` for Atlas A2 training products, `ascend910_93` for Atlas A3 training products, and `ascend950` for Ascend 950PR&950DT products.

Clone the flash-linear-attention-npu repository and go to the root directory of the repository:

```bash
git clone https://github.com/flashserve/flash-linear-attention-npu.git
cd flash-linear-attention-npu

# For Ascend 950PR&950DT products, use commit id: 90176b44321e; for Atlas A3 training products and Atlas A2 training products, use commit id: e22e0bf
git checkout {corresponding commit id}
```

See the README in the [flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/3167fe36bd1d5b2bc1dc34b3594483383443a507/README.md) repository for installation steps.

> **Note:** Make sure `gawk` and `cmake>=3.16` are installed in the build environment; otherwise the subsequent environment check or compilation fails. You can install them with the following commands.

```shell
# Ubuntu / Debian
apt-get update
apt-get install -y gawk
# openEuler / CentOS / RHEL
yum install -y gawk

# Avoid installing a cmake lower than 3.16 from the software source of an old system
python -m pip install "cmake>=3.16"
cmake --version
```

The following installation commands are recommended:

```shell
# source the actual CANN path
source /usr/local/Ascend/cann/set_env.sh

python -m pip install -r requirements.txt
python scripts/check_npu_env.py

# Select the target SoC according to the training device: Atlas A2 training products=ascend910b, Atlas A3 training products=ascend910_93, Ascend 950PR&950DT products=ascend950.
# The following command takes Atlas A3 training products as an example; for Atlas A2 training products/Ascend 950PR&950DT products, replace it with ascend910b/ascend950 respectively.
FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py

# build_wheel.py outputs the exact path of the wheel built this time and the corresponding installation command. Copy and run that command.
# You must use the exact file name from the output to avoid a wildcard picking up an old wheel in dist/.
```

Check whether fla_npu is installed successfully:

```bash
# A successful import of fla_npu means that the OPP and op_api embedded in the wheel load properly; True indicates that all interfaces required by Kimi-K3 are present.
python -c "import fla_npu; from fla_npu.ops import ascendc; names = ('chunk_fwd_o', 'chunk_kda_fwd', 'chunk_kda_bwd'); missing = [name for name in names if not hasattr(ascendc, name)]; assert not missing, f'missing fla-npu Kimi-K3 AscendC APIs: {missing}'; print('Kimi-K3 AscendC API check passed.')"

# Display Packaged wheel API check passed.
python scripts/check_packaged_wheel_api.py
```

### 5. Install ops-nn for the AscendC Version of SituGLU

The MLP activation of Kimi-K3 uses the SituGLU structure. The SiTU activation `beta * tanh(gate / beta) * sigmoid(gate)` is applied to the gate branch, and the result is then multiplied element-wise with the up branch; when `linear_beta` is configured in the model, the up branch first goes through the `linear_beta * tanh(up / linear_beta)` transform. SiTU can be regarded as a generalized form of SiLU (Swish) with a saturating gate: `beta` is the saturation bound of the output, and when `beta` is large, SiTU approximately degenerates into SiLU.

When `situ_glu_implementation: ascendc`, the above "activation + gated multiply" computation is completed in one pass by the AscendC fused operator in the ops-nn repository (forward `situ_glu` and backward `situ_glu_grad`). For an introduction to the operators, see: [ops-nn situ_glu](https://gitcode.com/cann/ops-nn/tree/master/activation/situ_glu). `triton` uses the in-repository Triton fused operator (`mindspeed_mm/fsdp/ops/glu/situ_triton.py`, which depends on Triton-Ascend). `eager` is a torch small-operator implementation that can be used for functional verification.

To use the AscendC version of SituGLU, install ops-nn. The installation steps are as follows:

```shell
# Clone the code
git clone https://gitcode.com/cann/ops-nn.git && cd ops-nn
git checkout b7af75e68cc07
# Compile according to the chip type
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc="${soc_series}" --ops=situ_glu,situ_glu_grad -j16
# Install the operator package
./build_out/*.run
bash build.sh --torch_extension
pip install build_out/*.whl
# When using it, import the environment variables prompted during installation
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}
```

The values of `${soc_series}` corresponding to the product names are as follows. Pass them according to the actual scenario:

- Atlas A2 training products: the value is `ascend910b`
- Atlas A3 training products: the value is `ascend910_93`
- Ascend 950PR&950DT products: the value is `Ascend950`

### 6. Install ops-transformer for the AscendC Version of attn_res

Kimi-K3 uses the `attn_res` (attention residual) mechanism to replace the fixed residual connection of the traditional Transformer: every `attn_res_block_size` layers, the model appends the current hidden states to the `block_residual` residual history. Before the attention and MLP computation of each layer (and at the model output position), the residual history is concatenated with the current prefix sum, normalized by RMSNorm, and then each history block is scored with a learnable projection weight and fused by softmax weighting to obtain the residual input at that position, which realizes soft selection of cross-layer residual paths.

When `attn_res_implementation: ascendc`, the above "normalization + scoring + weighted fusion" computation is completed by the AscendC fused operator in the ops-transformer repository, so ops-transformer must be installed. `triton` is an in-repository Triton fused operator (depends on Triton-Ascend and does not require ops-transformer). `eager` is a torch small-operator implementation that can be used for functional verification.

The installation steps are as follows:

```shell
# Clone the code
git clone https://gitcode.com/cann/ops-transformer.git && cd ops-transformer
# Check out the corresponding commit id
git checkout a041b05638

# Compile according to the chip type
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc="${soc_series}" --ops=block_attention_residuals,block_attention_residuals_grad -j16
bash build/cann-ops-transformer-custom_linux-aarch64.run
# Compile and install the torch dependency
bash build.sh --torch_extension
pip install torch_extension/dist/*.whl --force-reinstall --no-deps
# When using it, import the environment variables prompted during installation
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

The values of `${soc_series}` corresponding to the product names are as follows. Pass them according to the actual scenario:

- Atlas A2 training products: `ascend910b`
- Atlas A3 training products: `ascend910_93`
- Ascend 950PR&950DT products: `Ascend950`

### 7. Install MindSpeed-Ops to Support the Triton Version of causal conv1d

When `causal_conv1d_implementation: triton`, the KDA short-conv operator of Kimi-K3 uses the Triton causal conv1d fused operator provided by the MindSpeed-Ops repository, so MindSpeed-Ops must be installed.

The installation steps are as follows:

```shell
# Clone the code
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git && cd MindSpeed-Ops
# Install
pip install -e . --no-build-isolation --no-deps
```

---

<a id="jump2"></a>

## Dataset Preparation and Processing

- Training with a **real dataset**: see [Building Data for VL Models · Using a Real Dataset](../../docs/en/features/data/building_data_for_VLModel.md#real-data) (download COCO2017 → download the LLaVA-Instruct-150K annotations → run the conversion script to generate `mllm_format_llava_instruct_data.json`).
- Functional/performance testing with **mock data**: see [Building Data for VL Models · Using Mock Data](../../docs/en/features/data/building_data_for_VLModel.md#mock-data).

## Training

<a id="jump3.1"></a>

### 1. Preparations

Download the model files from Hugging Face and place the following files in the local `mindspeed_mm/fsdp/models/kimi_k3` path.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

```shell
# Set HF_PATH to the path where the files downloaded from Hugging Face are stored
HF_PATH="/download/Kimi-K3"
# Set MM_PATH to the root path of MindSpeed MM
MM_PATH="/home/workspace/MindSpeed-MM"

cd ${HF_PATH}
cp -f \
  config.json \
  configuration_kimi_k3.py \
  encoding_k3.py \
  generation_config.json \
  kimi_k3_processor.py \
  kimi_k3_vision_processing.py \
  media_utils.py \
  preprocessor_config.json \
  tiktoken.model \
  tokenizer_config.json \
  ${MM_PATH}/mindspeed_mm/fsdp/models/kimi_k3/
cd ${MM_PATH}
```

> **Note**: The repository already contains the model implementation files adapted for MindSpeed MM FSDP2 (`modeling_kimi_k3.py`, `modeling_kimi_linear.py`, `tokenization_kimi.py`, and `kimi_moe_patch.py`). Do not overwrite them with the files of the same name from the model repository.

Kimi-K3 requires multi-node training configuration. To launch multi-node training, modify the `MASTER_ADDR`, `NNODES`, and `NODE_RANK` variables in the launch script:

``` shell
MASTER_ADDR: IP address of the master node
NNODES: total number of nodes
NODE_RANK: index of the current node
```

Before configuring the scripts, complete the preparatory work, including **environment installation** and **dataset preparation and processing**. For details, see the corresponding sections.

<a id="jump3.2"></a>

### 2. Parameter Configuration

The following configuration items are set in `kimik3_config.yaml`.

| Configuration Item | Configuration Path | Parameter Description | Adjustment Description |
|--------|----------|----------|----------|
| `ulysses_parallel_size` | `parallel` | ulysses-cp parallelism size | Not enabled when the value is 1; adjust it according to the actual situation. |
| `expert_parallel_size` | `parallel` | EP size | Not enabled when the value is 1; applies to MoE models only. |
| `ep_plan` | `parallel` | EP scheduling policy configuration | Contains subfields such as `dispatcher` and `use_npu_fused_ops`; `dispatcher` can be set to `alltoall` |
| `num_to_forward_prefetch` | `parallel->fsdp_plan` | Prefetch the parameters of subsequent layers during forward computation. | Reduces the communication wait overhead. |
| `num_to_backward_prefetch` | `parallel->fsdp_plan` | Prefetch the parameters of subsequent layers during backward computation. | Reduces the communication wait overhead. |
| `enable_preload` | `data->dataloader_param` | Data preloading switch | When enabled, data loading overlaps with computation, which reduces the training wait time. |
| `use_grouped_expert_matmul` | `model` | Switch for the MoE expert grouped matmul fused operator | When enabled, NPU fused operators are used to accelerate MoE expert computation. |
| `kda_implementation` | `model` | KDA operator implementation selection | `triton`: triton-ascend-kernels fused operator (default), requires Triton-Ascend and the matching operator library<br>`ascendc`: AscendC fused operator (NPU only)<br>`eager`: in-repository small-operator implementation, can be used for functional verification |
| `causal_conv1d_implementation` | `model` | KDA short-conv operator implementation selection | `triton`: triton implementation (default)<br>`ascendc`: fla_npu AscendC fused operator (NPU only), requires fla-npu; see [Install fla-npu for AscendC Adaptation](#4-install-fla-npu-for-ascendc-adaptation) |
| `situ_glu_implementation` | `model` | SituGLU operator implementation selection | `ascendc`: ops-nn AscendC fused operator (default, NPU only), requires ops-nn; see [Install ops-nn for the AscendC Version of SituGLU](#5-install-ops-nn-for-the-ascendc-version-of-situglu)<br>`triton`: in-repository Triton fused operator (depends on Triton-Ascend)<br>`eager`: torch small-operator implementation, can be used for functional verification |
| `attn_res_implementation` | `model` | attn_res operator implementation selection | `ascendc`: ops-transformer AscendC fused operator (default, NPU only), requires ops-transformer; see [Install ops-transformer for the AscendC Version of attn_res](#6-install-ops-transformer-for-the-ascendc-version-of-attn_res).<br>`triton`: in-repository Triton fused operator (depends on Triton-Ascend)<br>`eager`: torch small-operator implementation, can be used for functional verification |
| `skip_flash_attn_recompute` | `model` | Skip flash attention recomputation of the full attention layers | Selective recomputation; recomputation and `enable_activation_offload` must be enabled at the same time |
| `skip_kda_recompute` | `model` | Skip KDA recomputation of the linear attention layers | Selective recomputation; recomputation and `enable_activation_offload` must be enabled at the same time. |
| `recompute` | `features` | Recomputation switch | When enabled, device memory usage is reduced. |
| `enable_activation_offload` | `features` | Switch for asynchronously offloading activations to host-side memory | When enabled, device memory usage is reduced; `apply_modules` specifies the modules for which this feature is enabled. |
| `enable_chunk_loss` | `features` | ChunkLoss feature switch | Must be used together with `chunkloss_plan`. When enabled, it greatly reduces memory spikes during loss computation. For details, see the [ChunkLoss documentation](../../docs/en/features/optimization/chunkloss.md). |
| `enable_chunk_mbs` | `features` | Whether to enable the ChunkMBS feature | Must be used together with `chunkmbs_plan`. When enabled, the MicroBatch dimension is split into multiple micro-chunks that are computed in sequence, which compresses the activation memory peak and improves training throughput. For details, see the [ChunkMBS documentation](../../docs/en/features/optimization/chunkmbs.md). |
| `mtp_num_layers` | `model` | Number of auxiliary prediction depths of the generic MTP | Defaults to `0` (disabled); a positive integer `N` adds `N` auxiliary prediction targets that share one MTP decoder by default; starting from `1` is recommended. |
| `mtp_loss_scaling_factor` | `model` | Weight of the MTP auxiliary loss | Defaults to `0.1`; the training objective is the main loss plus this coefficient multiplied by the average of the MTP losses at all depths. |
| `mtp_adapter` | `model` | Module path, position interface, and decoder construction configuration of the generic MTP | The example explicitly specifies the backbone, the position mode, and the component classes, and uses default values for the remaining fields; leave `rotary_emb` unset for NoPE. For details, see [Generic MTP](#5-generic-mtp-configuration). |
| `decoder_class` | `model->mtp_adapter` | MTP decoder construction class | Kimi uses `mindspeed_mm.fsdp.models.mtp_decoders.PlainResidualDecoder`, which combines existing components and avoids depending on the KDA/Attention Residual states of the backbone. |
| `layer_kwargs` | `model->mtp_adapter` | Component classes and independent configuration of the common decoder | The example already fills in KimiMLAAttention, KimiMLP, and KimiRMSNorm; `config_overrides.skip_flash_attn_recompute: false` takes effect only for MTP and does not modify the switch of the same name in the backbone. |
| `apply_modules` | `parallel->fsdp_plan` | Manually specify FSDP sharding modules | Both examples already configure `mtp` at the end of the list; for a custom configuration, keep the original list and append it manually, because the Trainer does not supplement or reorder it automatically. |
| `freeze` | `model` | Manually freeze the parameters of matching modules | Optional; `mtp` freezes the MTP's own parameters, and `mtp.layers.{*}` freezes only the MTP decoder; when no match is configured, nothing is frozen, and the shared embedding/head is configured separately by its own path. |

[Data Directory Configuration]

Modify the dataset paths in `kimik3_config.yaml` according to the actual situation, including fields such as `model_name_or_path`, `dataset_dir`, and `dataset`.

Example: if you unzip the images to `/home/user/data/coco/COCO2017/train2017/` as described in the data preparation section, and save the converted annotation file as `/home/user/data/coco/mllm_format_llava_instruct_data.json`, the configuration is as follows:
Set `dataset_dir` to `/home/user/data/coco/COCO2017`;
Set `dataset` to `/home/user/data/coco/mllm_format_llava_instruct_data.json`.

> **Note**: At runtime, `dataset_dir` is concatenated with the relative image path in the annotation JSON (such as `./train2017/000000033471.jpg`). Therefore, `dataset_dir` must be set to **the parent directory of the directory where the images are actually located** (that is, the parent directory of `train2017/`); otherwise a `FileNotFoundError` is reported because the images cannot be found. For details, see [VL Model Data Preparation](../../docs/en/features/data/building_data_for_VLModel.md).

[Module Freezing Configuration]

Custom frozen modules are supported. Configure the modules to freeze in the `model->freeze` field of `kimik3_config.yaml` to freeze the corresponding modules.

[Model Saving/Loading Configuration]

Configure the `training` parameters of `kimik3_config.yaml` according to the actual situation, including the save path and the save intervals (`save` and `save_interval`). For resumable training, set `load` to the checkpoint path. `load_format`/`save_format` support the `hf` and `dcp` formats, and the format is detected automatically when configured as `auto`.

[EP Configuration]

Configure `expert_parallel_size` in `kimik3_config.yaml` according to actual requirements (EP is not enabled when the value is `1`).

[Performance Optimization Configuration]

- Recomputation
  - Configure it in `features.recompute`: `true` enables it and `false` disables it.
  - When enabled, it reduces device memory usage.
- [ChunkLoss](../../docs/en/features/optimization/chunkloss.md)
  - Configure it in `features.enable_chunk_loss`: `true` enables it and `false` disables it.
  - `features.chunkloss_plan.chunk_size` means that the loss is split into small chunks of `chunk_size` along the sequence dimension for computation.
  - When enabled, it greatly reduces memory spikes during loss computation and lowers overall device memory usage.
- [async activation offload](../../docs/en/features/memory/async_activation_offload.md)
  - Configure it in `features.enable_activation_offload`: `true` enables it and `false` disables it.
  - When enabled, the activations at the recomputation entry are asynchronously offloaded to the host side, which further reduces device memory usage when recomputation is enabled.
- [ChunkMBS](../../docs/en/features/optimization/chunkmbs.md)
  - Configure it in `features.enable_chunk_mbs`: `true` enables it and `false` disables it.
  - `features.chunkmbs_plan.chunk_mbs` indicates the `micro_batch_size` of a single computation after partitioning.
  - Enabling this feature requires enabling recomputation and async activation offload at the same time. It increases the computation density of a single unshard in FSDP2 and improves overall throughput.
- Selective recomputation
  - When recomputation is enabled, you can skip the KDA recomputation of the linear attention layers or the flash attention recomputation of the full attention layers, and asynchronously offload the intermediate tensors that are saved, which reduces the amount of computation and improves training throughput without changing device memory usage.
  - Configure `model.skip_kda_recompute` to specify whether to skip the KDA recomputation of the linear attention layers. `true` skips it and `false` does not skip it.
  - Configure `model.skip_flash_attn_recompute` to specify whether to skip the flash attention recomputation of the full attention layers. `true` skips it and `false` does not skip it.
  - Enabling this feature requires enabling recomputation and async activation offload at the same time.
- MoE fused operators
  - Configure it in `model.use_grouped_expert_matmul`: `true` enables it and `false` disables it.
  - When enabled, the MoE router expert weights are organized as a 3-D tensor, and the NPU grouped GEMM/permute/unpermute fused operators are used to accelerate expert computation.

[Single-Node Running Configuration]

Configure the parameters of `examples/kimi_k3/finetune_kimik3.sh` as follows:

```shell
# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/ascend-toolkit/set_env.sh
NPROC_PER_NODE=16
MASTER_ADDR=localhost
MASTER_PORT=6087
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPROC_PER_NODE*$NNODES))
```

[Multi-Node Running Configuration]

To launch multi-node training, modify the `MASTER_ADDR`, `NNODES`, and `NODE_RANK` variables in the launch script.

``` shell
MASTER_ADDR: IP address of the master node
NODE_RANK: index of the node
NNODES: total number of nodes
```

<a id="jump3.3"></a>

### 3. Restricted-Scenario Support

The scenarios verified in the current version are as follows. Additional capabilities are being added.

- **Reduced-layer training**: training is verified based on a model configuration with fewer layers and fewer experts.
  - Adjust the number of layers: modify the `num_hidden_layers` field in `config.json` under the model configuration path `mindspeed_mm/fsdp/models/kimi_k3`.
  - Adjust the number of experts: modify the `num_experts` field in `config.json`. Note that it must be adjusted together with `expert_parallel_size` in `kimik3_config.yaml` (the number of experts must be divisible by the EP size).
  - Reference configuration: currently, a single Ascend 950PR&950DT product node can be configured with `num_hidden_layers=8` and `num_experts=64`, and with this model configuration, a single node with 8 devices supports sequence training of up to 16k. `examples/kimi_k3/kimik3_config_A5.yaml` is the recommended configuration for single-node training on Ascend 950PR&950DT products in this scenario and can be used for performance testing.

- **CP long-sequence training**: ulysses-cp long-sequence training is supported. Configure `parallel->ulysses_parallel_size` in `kimik3_config.yaml` to adjust the parallelism size (not enabled when the value is `1`).

<a id="jump3.4"></a>

### 4. Start Training

(1) Modify the `data->dataset_param->basic_parameters->dataset` field in `kimik3_config.yaml` to configure the actual dataset path.

(2) Start training (currently only the reduced-layer and reduced-expert scenario is supported).

```shell
bash examples/kimi_k3/finetune_kimik3.sh
```

### 5. Generic MTP Configuration

Kimi-K3 is integrated through the generic MTP of the framework. Both example configurations ([kimik3_config.yaml](kimik3_config.yaml) and [kimik3_config_A5.yaml](kimik3_config_A5.yaml)) already contain the following fields, with `mtp_num_layers: 0` by default. Change it to `1` to enable MTP.

```yaml
model:
  mtp_num_layers: 1             # Auxiliary prediction depth: 0 disables it, 1 additionally predicts t+2
  mtp_loss_scaling_factor: 0.1  # Auxiliary loss weight, 0.1 by default, adjustable
  mtp_adapter:
    hidden_state_module: language_model.model
    position_ids_mode: mrope
    decoder_class: mindspeed_mm.fsdp.models.mtp_decoders.PlainResidualDecoder
    layer_kwargs:
      attention_class: mindspeed_mm.fsdp.models.kimi_k3.modeling_kimi_linear.KimiMLAAttention
      mlp_class: mindspeed_mm.fsdp.models.kimi_k3.modeling_kimi_linear.KimiMLP
      norm_class: mindspeed_mm.fsdp.models.kimi_k3.modeling_kimi_linear.KimiRMSNorm
      config_overrides:
        skip_flash_attn_recompute: false
```

Value description of each field:

| Field | Description |
|---|---|
| `position_ids_mode: mrope` | Kimi-K3 uses three-axis position IDs; the MTP attention is NoPE, so `rotary_emb` is not configured. |
| `decoder_class`/`layer_kwargs` | The Kimi backbone layers contain hybrid KDA/MLA attention and cross-layer Attention Residual states and cannot be used directly for MTP, so `PlainResidualDecoder` is used to combine MLA, MLP, and RMSNorm. |
| `config_overrides.skip_flash_attn_recompute: false` | MTP layers are not in the selective recomputation flow of the backbone, so only the configuration copy of MTP is modified and the backbone configuration stays unchanged. |

The remaining fields use default values: `decoder_layers`, `embed_tokens`, and `final_norm` are `layers`, `embed_tokens`, and `norm` under `language_model.model` respectively. `lm_head` is `language_model.lm_head`, and `share_decoder` is `true`.

The end of `parallel.fsdp_plan.apply_modules` in both examples already contains `mtp`. When ChunkLoss is enabled, `features.chunkloss_plan.apply_module` should be `language_model.lm_head`. For the complete field description, see the [FSDP2 Generic MTP Integration Guide](../../docs/en/features/optimization/fsdp2_mtp_adapter.md).

<a id="jump4"></a>

## Environment Variable Declaration

| Environment Variable                      | Description                                                                 | Value Description                                                                                         |
|-------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `TASK_QUEUE_ENABLE`           | Controls the level of the task_queue operator delivery queue optimization.                                    | `0`: Disabled<br>`1`: Enable level-1 optimization.<br>`2`: Enable level-2 optimization.                                              |
| `CPU_AFFINITY_CONF`           | Controls the processor affinity of CPU-side operator tasks, that is, binds tasks to cores.                                    | `0` or not set: Core binding is not enabled<br>`1`: Enable coarse-grained core binding.<br>`2`: Enable fine-grained core binding.                                     |
| `HCCL_CONNECT_TIMEOUT`        | Limits the timeout interval of the socket connection establishment process between different devices.                                  | Must be configured as an integer in the range `[120,7200]`. The default value is `120`, in `s`.                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | Controls the behavior of the caching allocator.                                                          | `expandable_segments:<value>`: Enables the expandable segments function of the memory pool, that is, the virtual memory feature.                                            |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy. | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. Existing `recordStream` marks are erased through `eraseStream`. This mode holds a weak reference to the tensor and does not extend the tensor's lifetime.<br>`2`: Enable multi-stream memory reuse. `recordStream` marks are skipped. This mode holds a strong reference to the tensor and may extend the tensor's lifetime.<br>`3`: Further optimizes memory reuse based on mode `1`, so that `recordStream` marks can be erased even if the tensor is released in advance. |
| `TRITON_ALWAYS_COMPILE`       | Controls whether Triton operators are always recompiled. | `0`: Do not recompile when the compilation cache is hit.<br>`1`: Force recompilation on every run (generally used for operator debugging). |

---

<a id="jump5"></a>

## Notes
