# InternVL3.5 pure FSDP2 使用指南

## 版本说明

本示例在 MindSpeed-MM pure FSDP2 后端支持
`InternVL3_5-30B-A3B-Instruct`。

参考实现：

```text
https://github.com/OpenGVLab/InternVL
commit_id=2410d1db
```

## 环境安装

请先按照 MindSpeed-MM
[安装指南](../../docs/zh/guides/installation/install_guide.md)完成环境安装。模型使用
Python 3.10、PyTorch 2.7.1 和对应版本 TorchNPU。

pure FSDP2 后端需要安装 MindSpeed：

```shell
git clone -b master https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed
pip install -e .
cd ../MindSpeed-MM
pip install -e .
```

## 权重准备

下载
[InternVL3_5-30B-A3B-Instruct](https://huggingface.co/OpenGVLab/InternVL3_5-30B-A3B-Instruct)
完整权重，保存到：

```text
ckpt/hf_path/InternVL3_5-30B-A3B-Instruct
```

使用仓库已有转换器生成 DCP 权重：

```shell
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export NON_MEGATRON=true
mm-convert ExpertMergeDcpConverter hf_to_dcp \
  --hf_dir ckpt/hf_path/InternVL3_5-30B-A3B-Instruct \
  --save_dir ckpt/convert_path/InternVL3_5-30B-A3B-Instruct \
  --dcp_prefix ""
```

在 `internvl3_5_config.yaml` 中，`model.model_name_or_path` 指向原始
HF 目录，`training.load` 指向转换后的 DCP 根目录。启动脚本将原始 HF
模型目录软链接为仓库根目录下的 `internvl`，供模型插件导入官方模型代码。
YAML 锚点 `HF_MODEL_LOAD_PATH` 供 `tokenizer_path` 和
`model.model_name_or_path` 共用，用于加载分词器和模型配置；启动脚本的
`HF_PATH` 用于创建上述模型代码软链接。两者指向同一个原始 HF 模型目录。

训练权重通过 `training.save` 指定输出目录，使用 DCP 格式保存：

```yaml
training:
  train_iters: 100000
  save_interval: 100000
  save: ckpt/save_path/InternVL3_5-30B-A3B-Instruct
  save_format: dcp
```

根据训练任务设置总训练步数 `train_iters`、保存间隔 `save_interval` 和
输出目录 `save`。`no_save_optim`、`no_save_rng` 控制是否跳过优化器状态和
随机数状态的保存；需要保存这些状态时，将对应字段设为 `false`。

## 数据准备

从
[InternVL-Chat-V1-2-SFT-Data](https://huggingface.co/datasets/OpenGVLab/InternVL-Chat-V1-2-SFT-Data)
获取官方训练数据，并按 InternVL 官方目录结构解压到
`dataset/playground`：

```text
dataset/playground
├── data
│   ├── ai2d
│   ├── coco
│   │   └── train2017
│   ├── docvqa
│   └── ...
└── opensource
    ├── ai2d_train_12k.jsonl
    ├── sharegpt4v_instruct_gpt4-vision_cap100k.jsonl
    ├── chartqa_train_18k.jsonl
    └── ...
```

配置中的数据路径与官方示例一致：

```yaml
data:
  dataset_param:
    basic_parameters:
      data_path: dataset/playground/opensource/sharegpt4v_instruct_gpt4-vision_cap100k.jsonl
      data_folder: dataset/playground/data
```

标注采用 InternVL ShareGPT JSONL 格式，单条数据示例：

```json
{"image":"coco/train2017/000000000009.jpg","conversations":[{"from":"human","value":"<image>\nDescribe the image."},{"from":"gpt","value":"A description."}]}
```

每条样本支持一张图片，对话中需包含一个 `<image>` 占位符。
当前图像预处理使用 `max_dynamic_patch: 1`，将图片通过 BICUBIC 插值直接
缩放至 448×448，再进行 ImageNet 归一化，不做补边，与 InternVL3.5 官方预处理一致。

## 特性支持

模型支持以下特性，通过 YAML 配置开启：

| 特性 | 配置字段 | 说明 |
|---|---|---|
| Ulysses 上下文并行（CP） | `parallel.ulysses_parallel_size` | 切分语言序列的激活值与 attention 计算；ViT encoder 按图内 token 维切分（token 级视觉 CP） |
| 专家并行（EP） | `parallel.expert_parallel_size` + `parallel.ep_plan` | 切分 MoE expert 参数，token 经 alltoall dispatcher 路由到所属 rank |
| 激活重计算 | `features.recompute` + `features.recompute_plan` | 反向时重算指定层前向，降低激活显存 |
| ChunkLoss | `features.enable_chunk_loss` + `features.chunkloss_plan` | lm_head 按 chunk 计算 logits 与交叉熵，避免完整 logits 驻留显存 |
| 激活值卸载 | `features.enable_activation_offload` + `features.activation_offload_plan` | 将反向前不需要的激活转移到 CPU |

`features.loss_cfg.loss_type: per_sample_loss` 表示先对每个样本的有效 token
求平均，再对样本求平均。

`model.attn_implementation: flash_attention_2` 使用 NPU 融合注意力。
开启 Ulysses CP 时，将该字段设为 `flash_attention_2`。

## 配置参数

根据实际路径配置 `internvl3_5_config.yaml` 中的模型、权重和数据目录。
默认使用完整模型，`model.num_hidden_layers: null` 沿用 checkpoint 的层数。

单机 8 卡并行配置如下：

| 配置字段 | 默认值 | 说明 |
|---|---|---|
| `parallel.fully_shard_parallel_size` | 8 | 非专家参数的 FSDP 分片数 |
| `parallel.ulysses_parallel_size` | 2 | 上下文并行度 |
| `parallel.data_parallel_size` | 4 | 数据并行度 |
| `parallel.expert_parallel_size` | 2 | 专家并行度 |
| `parallel.expert_fully_shard_parallel_size` | 4 | 专家参数的 FSDP 分片数 |
| `parallel.expert_data_parallel_size` | 1 | 专家参数副本数 |
| `parallel.ep_plan.dispatcher` | `alltoall` | 专家并行通信方式 |
| `training.micro_batch_size` | 1 | 每个数据并行 rank 的 micro batch size |
| `training.gradient_accumulation_steps` | 1 | 梯度累积步数 |

全局 batch size 为 `micro_batch_size × data_parallel_size ×
gradient_accumulation_steps`，默认值为 4。默认开启重计算、ChunkLoss 和
激活值卸载，使用 BF16 参数和 FP32 梯度规约。

## 启动训练

根据实际机器修改 `finetune_internvl3_5.sh` 中的 Ascend 环境路径。
默认启动参数为：

```shell
NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6010
NNODES=1
NODE_RANK=0
```

在仓库根目录执行：

```shell
bash examples/internvl3.5/finetune_internvl3_5.sh
```

脚本使用 `internvl3_5_config.yaml`。分布式启动参数支持通过环境变量设置，
例如指定通信端口：

```shell
MASTER_PORT=6011 \
  bash examples/internvl3.5/finetune_internvl3_5.sh
```

调整设备数或节点数时，同步配置 YAML 中的并行参数，使并行布局与
`NPUS_PER_NODE × NNODES` 一致。多机运行时，各节点使用相同的
`MASTER_ADDR`、`MASTER_PORT` 和 `NNODES`，并分别设置 `NODE_RANK`。

训练日志保存在 `logs/`，训练权重保存在 `training.save` 指定的目录。

## 环境变量

| 环境变量 | 说明 |
|---|---|
| `NON_MEGATRON` | 启用 pure FSDP2 后端 |
| `HCCL_CONNECT_TIMEOUT` | HCCL 建链超时时间 |
| `PYTORCH_NPU_ALLOC_CONF` | NPU 内存分配策略 |
| `MULTI_STREAM_MEMORY_REUSE` | 多流内存复用配置 |
| `TASK_QUEUE_ENABLE` | task queue 优化等级 |
| `CPU_AFFINITY_CONF` | CPU 算子任务绑核配置 |
