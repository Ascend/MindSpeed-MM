# Kimi-K3 使用指南

<p align="left">
</p>

## 目录

- [Kimi-K3 使用指南](#kimi-k3-使用指南)
  - [目录](#目录)
  - [版本说明](#版本说明)
    - [参考实现](#参考实现)
    - [变更记录](#变更记录)
  - [环境安装](#环境安装)
    - [1. 环境准备](#1-环境准备)
    - [2. 环境搭建](#2-环境搭建)
    - [3. 安装配套版本的Triton-Ascend](#3-安装配套版本的triton-ascend)
    - [4. 安装fla-npu以适配AscendC](#4-安装fla-npu以适配ascendc)
    - [5. 安装ops-nn以适配AscendC版本SituGLU](#5-安装ops-nn以适配ascendc版本situglu)
    - [6. 安装ops-transformer以适配AscendC版本attn\_res](#6-安装ops-transformer以适配ascendc版本attn_res)
    - [7. 安装MindSpeed-Ops以支持Triton版本causal conv1d](#7-安装mindspeed-ops以支持triton版本causal-conv1d)
    - [8. 实验特性：UDMA EP-MC2](#8-实验特性udma-ep-mc2)
  - [数据集准备及处理](#数据集准备及处理)
  - [训练](#训练)
    - [1. 准备工作](#1-准备工作)
    - [2. 配置参数](#2-配置参数)
    - [3. 受限场景支持](#3-受限场景支持)
    - [4. 启动训练](#4-启动训练)
    - [5. 通用 MTP 配置](#5-通用-mtp-配置)
  - [环境变量声明](#环境变量声明)
  - [注意事项](#注意事项)

## 版本说明

> 当前版本仅支持减层受限场景训练，使用前请先阅读[受限场景支持](#3-受限场景支持)章节。
> 更多能力正在支持，敬请期待！

### 参考实现

```shell
url=https://huggingface.co/moonshotai/Kimi-K3/tree/main
```

### 变更记录

2026.07.26: 首次支持Kimi-K3模型

2026.08.27: 新增SituGLU、attn_res AscendC融合算子支持及配套安装说明

---
<a id="jump1"></a>

## 环境安装

<a id="jump1.1"></a>

### 1. 环境准备

【模型开发时推荐使用配套的环境版本】

请参考[安装指南](https://gitcode.com/Ascend/MindSpeed-MM/tree/master/docs/zh/guides/installation/install_guide.md)，完成昇腾软件安装。

<a id="jump1.2"></a>

### 2. 环境搭建

拉取MindSpeed MM代码仓，并进入代码仓根目录：

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
cd MindSpeed-MM
```

执行如下指令一键安装：

```bash
bash scripts/install.sh --msbranch master
python -m pip install --upgrade --no-deps torch-npu==2.10.0.post6
python -m pip install tiktoken==0.12.0 transformers==4.56.2
```

注：推荐使用 CANN 9.2.0 或更高版本，则可以无需执行安装5、6小节的环境依赖

### 3. 安装配套版本的Triton-Ascend

Kimi-K3 的 KDA（Kimi Delta Attention）等线性注意力融合算子基于 Triton 实现，在昇腾环境下需要安装配套版本的 Triton-Ascend，请参考《Triton-Ascend》中的"[通过pip安装Triton-Ascend](https://triton-ascend.readthedocs.io/zh-cn/latest/installation_guide.html#piptriton-ascend)"章节，获取配套版本的Triton-Ascend安装指令。

KDA 算子实现依赖 `triton-ascend-kernels` 算子库（`modeling_kimi_linear.py` 中的 `chunk_kda` 来自该包）安装步骤如下：

```shell
# 拉取 triton-ascend-kernels 代码仓
git clone https://gitcode.com/Ascend/triton-ascend-kernels.git
cd triton-ascend-kernels

# 安装
pip install -e . --no-build-isolation --no-deps
```

### 4. 安装fla-npu以适配AscendC

Kimi-K3 的 KDA 短卷积算子（`causal_conv1d_implementation: ascendc`）以及 KDA 算子（`kimi_delta_attention: ascendc`）基于 fla-npu 的 AscendC 融合算子实现，需要安装 fla-npu。本文固定的 fla-npu commit 支持Atlas A2训练系列产品、Atlas A3训练系列产品、Ascend 950PR&950DT系列产品；构建 wheel 时须按目标芯片选择 SoC：Atlas A2训练系列产品使用 `ascend910b`，Atlas A3训练系列产品使用 `ascend910_93`，Ascend 950PR&950DT系列产品使用 `ascend950`。

拉取flash-linear-attention-npu代码仓，并进入代码仓根目录

```bash
git clone https://github.com/flashserve/flash-linear-attention-npu.git
cd flash-linear-attention-npu

# Ascend 950PR&950DT系列产品使用 commit id：90176b44321e，Atlas A3训练系列产品和Atlas A2训练系列产品使用 commit id：e22e0bf
git checkout ｛相应commit id｝
```

安装步骤：可参考fla-npu仓README：[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/blob/3167fe36bd1d5b2bc1dc34b3594483383443a507/README.md)

> **说明：** 请确保构建环境已安装 `gawk` 和 `cmake>=3.16`，否则后续环境检查或编译会失败。可参考以下命令安装：

```shell
# Ubuntu / Debian
apt-get update
apt-get install -y gawk
# openEuler / CentOS / RHEL
yum install -y gawk

# 避免旧版系统软件源安装到低于 3.16 的 cmake
python -m pip install "cmake>=3.16"
cmake --version
```

推荐使用以下安装命令

```shell
# source 实际的cann路径
source /usr/local/Ascend/cann/set_env.sh

python -m pip install -r requirements.txt
python scripts/check_npu_env.py

# 按训练设备选择目标 SoC：Atlas A2训练系列产品=ascend910b，Atlas A3训练系列产品=ascend910_93，Ascend 950PR&950DT系列产品=ascend950。
# 以下命令以Atlas A3训练系列产品为例；Atlas A2训练系列产品/Ascend 950PR&950DT系列产品请分别替换为 ascend910b/ascend950。
FLA_NPU_SOC=ascend910_93 python scripts/build_wheel.py

# build_wheel.py 会输出本次构建 wheel 的准确路径和对应安装命令，复制执行该命令。
# 必须使用输出中的准确文件名，避免通配符选中 dist/ 中的旧 wheel。
```

检验fla_npu是否安装成功

```bash
# import fla_npu 成功表示 wheel 内嵌 OPP 和 op_api 可正常加载；显示 True 表示 Kimi-K3 所需接口齐全。
python -c "import fla_npu; from fla_npu.ops import ascendc; names = ('chunk_fwd_o', 'chunk_kda_fwd', 'chunk_kda_bwd'); missing = [name for name in names if not hasattr(ascendc, name)]; assert not missing, f'missing fla-npu Kimi-K3 AscendC APIs: {missing}'; print('Kimi-K3 AscendC API check passed.')"

# 显示Packaged wheel API check passed.
python scripts/check_packaged_wheel_api.py
```

### 5. 安装ops-nn以适配AscendC版本SituGLU

Kimi-K3 的 MLP 激活采用 SituGLU 结构：对 gate 分支施加 SiTU 激活 `beta * tanh(gate / beta) * sigmoid(gate)`，再与 up 分支逐元素相乘；当模型配置 `linear_beta` 时，up 分支会先经过 `linear_beta * tanh(up / linear_beta)` 变换。SiTU 可视为带饱和门控的 SiLU（Swish）推广形式：`beta` 为输出的饱和界，当 `beta` 较大时 SiTU 近似退化为 SiLU。

`situ_glu_implementation: ascendc` 时，上述"激活 + 门控乘"计算由 ops-nn 仓的 AscendC 融合算子一次完成（前向 `situ_glu`、反向 `situ_glu_grad`），算子介绍见：[ops-nn situ_glu](https://gitcode.com/cann/ops-nn/tree/master/activation/situ_glu)；`triton` 使用仓内 Triton 融合算子（`mindspeed_mm/fsdp/ops/glu/situ_triton.py`，依赖 Triton-Ascend）；`eager` 为 torch 小算子实现，可用于功能对齐验证。

使用 AscendC 版本 SituGLU 需安装 ops-nn，安装步骤如下：

```shell
# 拉取代码
git clone https://gitcode.com/cann/ops-nn.git && cd ops-nn
git checkout b7af75e68cc07
# 根据芯片类型进行编译
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc="${soc_series}" --ops=situ_glu,situ_glu_grad -j16
# 安装算子包
./build_out/*.run
bash build.sh --torch_extension
pip install build_out/*.whl
# 使用需导入安装过程中提示的环境变量
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}
```

产品名对应的`${soc_series}`取值如下，请按实际场景传参：

- Atlas A2训练系列产品：取值为ascend910b
- Atlas A3训练系列产品：取值为ascend910_93
- Ascend 950PR&950DT系列产品：取值为Ascend950

### 6. 安装ops-transformer以适配AscendC版本attn_res

Kimi-K3 采用 attn_res（attention residual）机制替代传统 Transformer 的固定残差连接：模型每 `attn_res_block_size` 层将当前 hidden states 追加到 `block_residual` 残差历史中；在每层的注意力与 MLP 计算前（以及模型输出位置），将残差历史与当前前缀和拼接，经 RMSNorm 归一化后，用可学习的投影权重对每个历史块打分，再经 softmax 加权融合得到该位置的残差输入，实现跨层残差路径的软选择。

`attn_res_implementation: ascendc` 时，上述"归一化 + 打分 + 加权融合"计算使用 ops-transformer 仓的 AscendC 融合算子完成，需安装 ops-transformer；`triton` 为仓内 Triton 融合算子（依赖 Triton-Ascend，无需安装 ops-transformer）；`eager` 为 torch 小算子实现，可用于功能对齐验证。

安装步骤如下：

```shell
# 拉取代码
git clone https://gitcode.com/cann/ops-transformer.git && cd ops-transformer
# 检出到对应commit id
git checkout a041b05638

# 根据芯片类型进行编译
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc="${soc_series}" --ops=block_attention_residuals,block_attention_residuals_grad -j16
bash build/cann-ops-transformer-custom_linux-aarch64.run
# 编译安装torch 依赖
bash build.sh --torch_extension
pip install torch_extension/dist/*.whl --force-reinstall --no-deps
# 使用时需要导入按照过程中提示的环境变量
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/custom_transformer/op_api/lib/:${LD_LIBRARY_PATH}
```

产品名对应的`${soc_series}`取值如下，请按实际场景传参：

- Atlas A2训练系列产品：取值为ascend910b
- Atlas A3训练系列产品：取值为ascend910_93
- Ascend 950PR&950DT系列产品：取值为Ascend950

### 7. 安装MindSpeed-Ops以支持Triton版本causal conv1d

Kimi-K3 的 KDA 短卷积算子在 `causal_conv1d_implementation: triton` 时使用 MindSpeed-Ops 仓提供的 Triton 版本 causal conv1d 融合算子实现，需安装 MindSpeed-Ops。

安装步骤如下：

```shell
# 拉取代码
git clone https://gitcode.com/Ascend/MindSpeed-Ops.git && cd MindSpeed-Ops
# 安装
pip install -e . --no-build-isolation --no-deps
```

### 8. 实验特性：UDMA EP-MC2

UDMA EP-MC2是基于AI Vector直驱URMA通信的EP计算通信融合特性，该特性目前还在实验阶段，仅支持 Ascend 950PR&950DT系列产品：

首先需要下载和安装deepep库

```shell
# 拉取代码
git clone https://github.com/lueelu/DeepEP.git && cd DeepEP
git fetch origin pull/38/head:pr-38 && git checkout pr-38
# 安装
source /path/to/ascend-toolkit/set_env.sh
export DEEPEP_NPU_ARCH=Ascend950
python -m pip install -r requirements-build.txt -r requirements-dev.txt
bash scripts/prepare_ep_gmm_fused_dependencies.sh
# 编译打包
DEEPEP_BUILD_EP_GMM_FUSED=ON python -m build --wheel --no-isolation
# 单独安装：替换为本次生成的实际文件名
python -m pip install --force-reinstall --no-deps dist/实际文件名.whl
```

使用udma ep-mc2时，需要修改yaml配置文件

```yaml
parallel:
  ......
  ep_plan:
    apply_modules:
      - language_model.model.layers.{*}.block_sparse_moe.experts
    dispatcher: mc2_udma # alltoall | mc2 | mc2_udma | chunkmoe
    use_npu_fused_ops: true
```

---

<a id="jump2"></a>

## 数据集准备及处理

- 使用**真实数据集**训练：参考[针对VL模型的数据构造 · 使用真实数据集](../../docs/zh/features/data/building_data_for_VLModel.md#real-data)（下载COCO2017 → 下载LLaVA-Instruct-150K标注 → 运行转换脚本生成`mllm_format_llava_instruct_data.json`）。
- 使用**虚构数据**做功能/性能测试：参考[针对VL模型的数据构造 · 使用虚构数据](../../docs/zh/features/data/building_data_for_VLModel.md#mock-data)。

## 训练

<a id="jump3.1"></a>

### 1. 准备工作

从Huggingface库下载模型文件，并将下列文件放置于本地`mindspeed_mm/fsdp/models/kimi_k3`路径下：

> [!NOTE]
>
> 如无法顺利访问HuggingFace社区下载资源，推荐前往ModelScope下载，需关注待下载文件的正确性与安全性。

```shell
# HF_PATH配置为HuggingFace库下载文件的存放路径
HF_PATH="/download/Kimi-K3"
# MM_PATH配置为MindSpeed-MM根目录路径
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

> **说明**：代码仓中已包含适配 MindSpeed-MM FSDP2 的模型实现文件（`modeling_kimi_k3.py`、`modeling_kimi_linear.py`、`tokenization_kimi.py`、`kimi_moe_patch.py`），请勿使用模型仓库中的同名文件覆盖。

Kimi-K3 模型需要配置多机训练，如需拉起多机训练，请修改启动脚本下的 `MASTER_ADDR`、`NNODES` 以及 `NODE_RANK` 变量：

``` shell
MASTER_ADDR: 主节点IP地址
NNODES: 总节点数量
NODE_RANK: 当前节点序号
```

配置脚本前需要完成前置准备工作，包括：**环境安装**、**数据集准备及处理**，详情可查看对应章节。

<a id="jump3.2"></a>

### 2. 配置参数

以下配置项在 `kimik3_config.yaml` 中设置：

| 配置项 | 配置路径 | 参数说明 | 调整说明 |
|--------|----------|----------|----------|
| `ulysses_parallel_size` | `parallel` | ulysses-cp 并行度 | 值为1时不开启，根据实际情况调整；|
| `expert_parallel_size` | `parallel` | EP专家并行度 | 值为1时不开启，仅对MoE模型生效 |
| `ep_plan` | `parallel` | EP调度策略配置 | 包含`dispatcher`、`use_npu_fused_ops`等子字段，`dispatcher`可选`alltoall` |
| `num_to_forward_prefetch` | `parallel->fsdp_plan` | 前向计算时预取后续层参数 | 减少通信等待开销 |
| `num_to_backward_prefetch` | `parallel->fsdp_plan` | 反向计算时预取后续层参数 | 减少通信等待开销 |
| `enable_preload` | `data->dataloader_param` | 数据预加载开关 | 开启后数据加载与计算重叠，减少训练等待时间 |
| `use_grouped_expert_matmul` | `model` | MoE专家分组矩阵乘融合算子开关 | 开启后使用NPU融合算子加速MoE专家计算 |
| `kda_implementation` | `model` | KDA算子实现选择 | `triton`: triton-ascend-kernels融合算子（默认），需安装Triton-Ascend及配套算子库<br>`ascendc`: AscendC融合算子（仅NPU）<br>`eager`: 仓内小算子实现，可用于功能对齐验证 |
| `causal_conv1d_implementation` | `model` | KDA短卷积算子实现选择 | `triton`: triton实现（默认）<br>`ascendc`: fla_npu AscendC融合算子（仅NPU），需安装fla-npu，参考[安装fla-npu以适配AscendC](#4-安装fla-npu以适配ascendc) |
| `situ_glu_implementation` | `model` | SituGLU算子实现选择 | `ascendc`: ops-nn AscendC融合算子（默认，仅NPU），需安装ops-nn，参考[安装ops-nn以适配AscendC版本SituGLU](#5-安装ops-nn以适配ascendc版本situglu)<br>`triton`: 仓内Triton融合算子（依赖Triton-Ascend）<br>`eager`: torch小算子实现，可用于功能对齐验证 |
| `attn_res_implementation` | `model` | attn_res算子实现选择 | `ascendc`: ops-transformer AscendC融合算子（默认，仅NPU），需安装ops-transformer，参考[安装ops-transformer以适配AscendC版本attn_res](#6-安装ops-transformer以适配ascendc版本attn_res)<br>`triton`: 仓内Triton融合算子（依赖Triton-Ascend）<br>`eager`: torch小算子实现，可用于功能对齐验证 |
| `skip_flash_attn_recompute` | `model` | 跳过full attention层flash attention重计算 | 选择性重计算，需同时使能重计算和`enable_activation_offload` |
| `skip_kda_recompute` | `model` | 跳过linear attention层KDA重计算 | 选择性重计算，需同时使能重计算和`enable_activation_offload` |
| `recompute` | `features` | 重计算开关 | 开启后可以节省显存占用 |
| `enable_activation_offload` | `features` | 激活值异步卸载到Host侧内存开关 | 开启后降低Device显存占用，`apply_modules`指定需要开启该特性的module |
| `enable_chunk_loss` | `features` | chunkloss特性开关 | 需与`chunkloss_plan`关联使用，开启后大幅降低loss计算时的显存尖刺，详细说明请参考[chunkloss文档](../../docs/zh/features/optimization/chunkloss.md) |
| `enable_chunk_mbs` | `features` | 是否开启chunkmbs特性 | 需与`chunkmbs_plan`关联使用，开启后将MicroBatch维度切分为多个微块依次计算，可压缩激活显存峰值并提升训练吞吐，详细说明请参考[chunkmbs文档](../../docs/zh/features/optimization/chunkmbs.md) |
| `mtp_num_layers` | `model` | 通用 MTP 辅助预测深度数量 | 默认 `0` 关闭；正整数 `N` 增加 `N` 个辅助预测目标，默认共享一个 MTP decoder；建议从 `1` 开始 |
| `mtp_loss_scaling_factor` | `model` | MTP 辅助损失权重 | 默认 `0.1`；训练目标为主 loss 加上该系数乘各深度 MTP loss 的平均值 |
| `mtp_adapter` | `model` | 通用 MTP 的模块路径、位置接口及 decoder 构造配置 | 示例显式指定主干、位置模式和组件类，其余字段使用默认值；NoPE 不填写 `rotary_emb`；详见[通用 MTP](#5-通用-mtp-配置) |
| `decoder_class` | `model->mtp_adapter` | MTP decoder 构造类 | Kimi 使用 `mindspeed_mm.fsdp.models.mtp_decoders.PlainResidualDecoder`，组合现有组件，避免依赖主干 KDA/Attention Residual 状态 |
| `layer_kwargs` | `model->mtp_adapter` | 公共 decoder 的组件类及独立配置 | 示例已填写 KimiMLAAttention、KimiMLP、KimiRMSNorm；`config_overrides.skip_flash_attn_recompute: false` 只作用于 MTP，不修改主干同名开关 |
| `apply_modules` | `parallel->fsdp_plan` | 手动指定 FSDP 分片模块 | 两份示例均已在列表末尾配置 `mtp`；自定义配置请保留原列表并手动追加，Trainer 不自动补充或重排 |
| `freeze` | `model` | 手动冻结匹配模块的参数 | 可选；`mtp` 冻结 MTP 自身参数，`mtp.layers.{*}` 只冻结 MTP decoder；不配置匹配项时不冻结，共享 embedding/head 按自身路径单独配置 |

【数据目录配置】

根据实际情况修改`kimik3_config.yaml`中的数据集路径，包括`model_name_or_path`、`dataset_dir`、`dataset`等字段。

示例：若按本文数据准备章节将图片解压到`/home/user/data/coco/COCO2017/train2017/`，并将转换后的标注文件保存为`/home/user/data/coco/mllm_format_llava_instruct_data.json`，此时配置如下：
`dataset_dir`配置为`/home/user/data/coco/COCO2017`；
`dataset`配置为`/home/user/data/coco/mllm_format_llava_instruct_data.json`。

> **注意**：运行时会将`dataset_dir`与标注 JSON 中的图片相对路径（如`./train2017/000000033471.jpg`）拼接，因此`dataset_dir`必须配置为**图片实际所在目录的父目录**（即`train2017/`的父目录），否则会报`FileNotFoundError`找不到图片。详见[VL模型数据准备](../../docs/zh/features/data/building_data_for_VLModel.md)。

【模块冻结配置】

当前支持自定义冻结模块，在`kimik3_config.yaml`中model->freeze字段中配置需要冻结的模块即可实现相应模块冻结。

【模型保存加载配置】

根据实际情况配置`kimik3_config.yaml`的`training`参数，包括保存路径以及保存间隔`save`、`save_interval`，断点续训场景配置`load`为checkpoint路径；`load_format`/`save_format`支持`hf`和`dcp`两种格式，配置为`auto`时自动识别。

【EP并行配置】

根据实际的需求配置`kimik3_config.yaml`中的`expert_parallel_size`（值为1时不开启EP）。

【性能优化配置】

- 重计算
  - 在`features.recompute`配置，`true`表示开启，`false`表示关闭。
  - 开启后可以节省显存占用
- [chunkloss](../../docs/zh/features/optimization/chunkloss.md)
  - 在`features.enable_chunk_loss`配置，`true`表示开启，`false`表示关闭
  - `features.chunkloss_plan.chunk_size`表示计算loss的时候在seq维度切分成大小为`chunk_size`的小块进行计算。
  - 开启后可以大幅降低loss计算时的显存尖刺，节省整体显存占用
- [async activation offload](../../docs/zh/features/memory/async_activation_offload.md)
  - 在`features.enable_activation_offload`配置，`true`表示开启，`false`表示关闭
  - 开启后可以异步将重计算入口的激活值offload至host侧，在开启了重计算的场景下可以进一步节省显存。
- [chunkmbs](../../docs/zh/features/optimization/chunkmbs.md)
  - 在`features.enable_chunk_mbs`配置，`true`表示开启，`false`表示关闭
  - `features.chunkmbs_plan.chunk_mbs`表示切分以后单次计算的`micro_batch_size`
  - 开启该特性时需要同时使能重计算和async activation offload特性，可以增加FSDP2单次unshard对应的计算密度，提高整网吞吐。
- 选择性重计算
  - 在开启重计算的场景下，可以跳过linear attention层的KDA重计算，或者full attention层的flash attention重计算，并异步offload中间保存的tensor，在显存占用不变的条件下，减少计算量，提升训练吞吐
  - 在`model.skip_kda_recompute`配置是否跳过linear attention层KDA的重计算，`true`表示跳过，`false`表示不跳过
  - 在`model.skip_flash_attn_recompute`配置是否跳过full attention层的flash attention的重计算，`true`表示跳过，`false`表示不跳过
  - 开启该特性时需要同时使能重计算和async activation offload特性
- MoE融合算子
  - 在`model.use_grouped_expert_matmul`配置，`true`表示开启，`false`表示关闭
  - 开启后MoE路由专家权重以3-D tensor组织，使用NPU grouped GEMM/permute/unpermute融合算子加速专家计算

【单机运行配置】

配置`examples/kimi_k3/finetune_kimik3.sh`参数如下

```shell
# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh
NPROC_PER_NODE=16
MASTER_ADDR=localhost
MASTER_PORT=6087
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPROC_PER_NODE*$NNODES))
```

【多机运行配置】

如需拉起多机训练，修改启动脚本下 MASTER_ADDR、NNODES以及NODE_RANK变量

``` shell
MASTER_ADDR: 主节点IP地址
NODE_RANK: 第几个节点
NNODES: 一共几个节点
```

<a id="jump3.3"></a>

### 3. 受限场景支持

当前版本已验证的场景如下。更多场景正在支持中，敬请期待！

- **减层训练**：基于减层、减专家模型配置进行训练验证；
  - 调整层数：修改模型配置路径 `mindspeed_mm/fsdp/models/kimi_k3` 下 `config.json` 中的 `num_hidden_layers` 字段；
  - 调整专家个数：修改 `config.json` 中的 `num_experts` 字段，注意需与 `kimik3_config.yaml` 中的 `expert_parallel_size` 配套调整（专家个数需能被EP并行度整除）；
  - 参考配置: 当前单台Ascend 950PR&950DT系列产品节点，可以配置`num_hidden_layers=8`、`num_experts=64`, 此模型配置下单机8卡最大可支持16k序列训练。`examples/kimi_k3/kimik3_config_A5.yaml` 是此场景下的单台Ascend 950PR&950DT系列产品节点训练的推荐配置，可用于性能测试。

- **CP 长序列训练**：支持 ulysses-cp 长序列训练，配置 `kimik3_config.yaml` 中 `parallel->ulysses_parallel_size` 调整并行度（值为1时不开启）。

<a id="jump3.4"></a>

### 4. 启动训练

(1) 修改 `kimik3_config.yaml` 中 `data->dataset_param->basic_parameters->dataset` 字段，配置实际的数据集路径；

(2) 启动训练（当前仅支持减层减专家场景）：

```shell
bash examples/kimi_k3/finetune_kimik3.sh
```

### 5. 通用 MTP 配置

Kimi-K3 通过框架的通用 MTP 接入。两份示例配置（[kimik3_config.yaml](kimik3_config.yaml)、[kimik3_config_A5.yaml](kimik3_config_A5.yaml)）已包含以下字段，默认 `mtp_num_layers: 0`，改为 `1` 即可开启：

```yaml
model:
  mtp_num_layers: 1             # 辅助预测深度：0 关闭，1 额外预测 t+2
  mtp_loss_scaling_factor: 0.1  # 辅助损失权重，默认 0.1，可调整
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

各字段的取值原因：

| 字段 | 说明 |
|---|---|
| `position_ids_mode: mrope` | Kimi-K3 使用三轴位置 ID；MTP attention 为 NoPE，因此不配置 `rotary_emb` |
| `decoder_class` / `layer_kwargs` | Kimi 主干层包含 KDA/MLA 混合注意力和跨层 Attention Residual 状态，不能直接用于 MTP，因此用 `PlainResidualDecoder` 组合 MLA、MLP 和 RMSNorm |
| `config_overrides.skip_flash_attn_recompute: false` | MTP 层不在主干的选择性重计算流程中，只修改 MTP 的配置副本，主干配置不变 |

其余字段使用默认值：`decoder_layers`、`embed_tokens`、`final_norm` 分别为 `language_model.model` 下的 `layers`、`embed_tokens`、`norm`，`lm_head` 为 `language_model.lm_head`，`share_decoder` 为 `true`。

两份示例的 `parallel.fsdp_plan.apply_modules` 末尾已包含 `mtp`。开启 ChunkLoss 时，`features.chunkloss_plan.apply_module` 应为 `language_model.lm_head`。字段完整说明见 [Multi-Token Prediction (MTP)](../../docs/zh/features/optimization/fsdp2_mtp_adapter.md)。

<a id="jump4"></a>

## 环境变量声明

| 环境变量                      | 描述                                                                 | 取值说明                                                                                         |
|-------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `TASK_QUEUE_ENABLE`           | 用于控制开启task_queue算子下发队列优化的等级                                    | `0`: 关闭<br>`1`: 开启Level 1优化<br>`2`: 开启Level 2优化                                              |
| `CPU_AFFINITY_CONF`           | 控制CPU端算子任务的处理器亲和性，即设定任务绑核                                    | 设置`0`或未设置: 表示不启用绑核功能<br>`1`: 表示开启粗粒度绑核<br>`2`: 表示开启细粒度绑核                                     |
| `HCCL_CONNECT_TIMEOUT`        | 用于限制不同设备之间socket建链过程的超时等待时间                                  | 需要配置为整数，取值范围`[120,7200]`，默认值为`120`，单位`s`                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | 控制缓存分配器行为                                                          | `expandable_segments:<value>`: 使能内存池扩展段功能，即虚拟内存特征                                            |
| `MULTI_STREAM_MEMORY_REUSE` | 配置多流内存复用策略 | `0`：关闭多流内存复用。<br>`1`：开启多流内存复用。通过 `eraseStream` 擦除已有的 `recordStream` 标记。该模式持有张量的弱引用，不会延长张量的生命周期。<br>`2`：开启多流内存复用。跳过 `recordStream` 标记。该模式持有张量的强引用，可能延长张量的生命周期。<br>`3`：在模式 `1` 的基础上进一步优化内存复用，即使张量提前释放，也能擦除 `recordStream` 标记。 |
| `TRITON_ALWAYS_COMPILE`       | 控制Triton算子是否总是重新编译 | `0`: 命中编译缓存时不重复编译<br>`1`: 每次运行强制重新编译（一般用于算子调试） |

---

<a id="jump5"></a>

## 注意事项
