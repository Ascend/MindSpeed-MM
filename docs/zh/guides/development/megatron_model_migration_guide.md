# MindSpeed MM Megatron 后端迁移指南

本文面向需要将新模型、新数据集或第三方训练流程接入 MindSpeed MM Megatron 后端的开发者，说明训练入口、模型接入、数据接入、配置与启动脚本、权重转换和运行验证的开发约定。

Megatron 后端基于 [MindSpeed](https://gitcode.com/Ascend/MindSpeed) 与 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 构建。模型可复用仓内并行组件，也可新增编码器、layer spec 或组装类。文中以 Qwen3-VL 说明组件选择和配置。

## 1. 先识别 Megatron 路线

仓内提供 Megatron、Megatron-FSDP2 和 FSDP2 三套训练后端。选择入口时，需同时核对模型构建方式和并行配置。

| 项目 | Megatron 后端（本文主线） | Megatron-FSDP2 后端 | FSDP2 后端 |
| --- | --- | --- | --- |
| 常见入口 | `pretrain_vlm.py`、`pretrain_sora.py` 等 | `pretrain_transformers.py`，部分其他 `pretrain_*` 入口 | `mindspeed_mm/fsdp/train/trainer.py` 或任务专用入口 |
| 模型构建 | `model_provider` 构建由 Megatron 组件组成的模型 | Transformers 风格模型配合 FSDP2 分片 | 模型插件注册，由 `ModelHub.build` 构建 |
| 并行配置 | TP、PP、CP、VPP 等模型并行参数 | `use_torch_fsdp2` 与额外 `fsdp2_config.yaml` | 顶层 YAML 的 `parallel` 配置 |
| 数据接入 | 数据 provider、`get_batch` 与仓内数据构建函数 | 复用 Megatron 风格数据回调 | 数据插件注册与 FSDP2 数据构建函数 |

本文以 `pretrain_vlm.py` 的模型接入为主线。视频生成、音频等任务需选择相应入口，核对模型调用和 loss 返回约定。FSDP2 的接入方式见 [FSDP2 迁移指南](./fsdp2_model_migration_guide.md)。

Megatron VLM 的调用链如下：

```text
torchrun → pretrain_vlm.py → mindspeed_mm.training.pretrain
  → merge_mm_args 读取 model / data / tools 配置
  → model_provider 构建模型
  → train_valid_test_datasets_provider 构建数据迭代对象
  → forward_step → get_batch → model.forward → loss_func
```

## 2. 迁移前准备

环境安装参考 [安装指导](../installation/install_guide.md)，模型和数据的准备方法参考对应案例文档。开始开发前，先确认以下信息：

| 准备项 | 需要确认什么 |
| --- | --- |
| 源仓入口 | 模型构建、权重加载、数据集构建和训练入口的位置 |
| 模型 I/O | `forward` 接收的 batch 字段、输出格式、loss 计算位置 |
| 运行资产 | 本地模型权重、tokenizer/processor、训练样本与模态数据根目录 |
| 并行需求 | TP/PP/CP 等需求，以及视觉、文本等子模块是否需要分别切分 |
| 权重格式 | 能否复用转换器，原始权重与训练模型的名称、布局和精度是否一致 |
| 参考实现 | 可复用的仓内组件、相近案例，以及用于精度对比的已验证实现 |

优先检查源模型与已有实现的差异。结构一致时通常只需补配置；有新的注意力、位置编码或模态连接方式时，再增加组件或调整组装类。现有案例的后端可能不同，复用前应核对其入口和模型构建路径。

例如 Qwen3-VL 已有视觉编码器、layer spec、DeepStack 处理和 Megatron 权重转换器，但 `examples/qwen3vl` 的现成训练配置使用 Megatron-FSDP2 或 FSDP2，迁入 Megatron 后端时需另配模型参数和启动脚本。

## 3. 训练入口与核心接口

### 3.1 五个核心接口

以下五个接口均定义在 [pretrain_vlm.py](../../../../pretrain_vlm.py) 中。`model_provider`、数据 provider 和 `forward_step` 传给共享训练循环 `pretrain`；`get_batch` 由 `forward_step` 调用，`loss_func` 由 `forward_step` 返回给训练框架。

| 接口 | 作用 |
| --- | --- |
| `model_provider` | 构建模型，处理流水线首尾 stage 标志与参数冻结 |
| `train_valid_test_datasets_provider` | 构建并返回训练、验证、测试所需的数据迭代对象 |
| `get_batch` | 取 batch、搬运设备并适配字段 |
| `forward_step` | 调用模型，返回 `(output_tensor, loss_func)` |
| `loss_func` | 按约定处理训练 loss、有效 token 统计和日志聚合 |

入口末尾的 `pretrain` 调用见 [pretrain_vlm.py](../../../../pretrain_vlm.py) 的 `__main__` 部分。新入口可参考下面的骨架，按任务实现五个接口，补充 batch 搬运、模型调用和 PP 分支：

```python
def forward_step(data_iterator, model):
    batch = get_batch(data_iterator)
    output_tensor = model(**batch)
    return output_tensor, loss_func


if __name__ == "__main__":
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=mm_extra_args_provider,
        args_defaults={"dataloader_type": "external"},
    )
```

### 3.2 模型构造

模型构造由 [pretrain_vlm.py](../../../../pretrain_vlm.py) 中的 `model_provider` 完成：

```text
args.mm.model → deepcopy → 设置 pre_process / post_process
  → _configure_modules：通过 get_model_config 转换各子模块配置
  → VLMModel（或新组装类）→ _apply_freezing
```

`_configure_modules` 分别处理视觉、音频和文本模块的配置，再调用 [transformer_model_config.py](../../../../mindspeed_mm/utils/transformer_model_config.py) 中的 `get_model_config`。该函数用子模块字段和全局并行参数构造 `TransformerConfig`，将校验后的字段写回 `ConfigReader`。

[vlm_model.py](../../../../mindspeed_mm/models/vlm_model.py) 中的 `VLMModel.__init__` 接收整体模型配置，按各子模块配置是否非空创建编码器和解码器。模块实现由子模块的 `model_id` 选择，登记位置见 4.2。

构造完成后，`_apply_freezing` 调用模型的 `freeze`。训练时，`forward_step` 还会读取 `add_image_encoder` 和 `image_encoder.post_process`。更换组装类时，需保留这些属性和接口，或同步修改入口。

### 3.3 模型输出与 loss

复用 `pretrain_vlm.py` 时，模型返回包含 `loss_dict` 的字典。具体要求随 loss 配置变化：

| 场景 | 输出约定 |
| --- | --- |
| 普通 loss 分支 | `loss_dict["loss"]` 为标量 loss，不能直接返回逐 token 向量 |
| 开启 `--calculate-per-token-loss` | CP 分支提供可求和的 loss 和 `token_nums`；非 CP 分支提供与 `loss_mask` 对齐的逐 token loss，或已求和的标量 loss 及 `loss_mask` |
| 开启 `log_tps` | 额外提供形状符合当前统计逻辑的 `logits` |
| 流水线中间 stage | 传递中间张量，由输出 stage 计算最终 loss |

按 token 归一化的回调会通过 `compute_token_level_loss` 组织 loss 总和与有效 token 数，再交给训练调度处理，不要预先按有效 token 数求均值。labels 移位、ignore index、有效 token mask 和归一化方式必须与参考实现一致。logits 按词表做 TP 切分时，应使用匹配分片布局和梯度语义的词表并行交叉熵。

上述协议针对 `pretrain_vlm.py`。Megatron-FSDP2 的 `pretrain_transformers.py` 和 FSDP2 的输出约定不同；新建入口可以调整 loss 的计算位置，但模型、`forward_step` 和 `loss_func` 必须成套适配。

## 4. 模型接入

Megatron 后端的模型代码主要放在 `mindspeed_mm/models/`：`vision/`、`text_decoder/`、`common/` 等目录提供共享组件，`vlm_model.py`、`sora_model.py` 等文件负责组装和模态间的数据传递。

### 4.1 选择接入方式

| 方式 | 适用场景 | 开发重点 |
| --- | --- | --- |
| 复用组件并补配置 | 模型结构与已接入实现一致 | 填写结构参数、组件 ID、并行与冻结设置 |
| 新增组件 | 有新的 attention、MLP、位置编码或编码器 | 实现组件、layer spec 并登记，核对与组装类的接口 |
| 新增组装类 | 模态组合或数据传递方式与现有实现不同 | 构建子模块，实现前向、loss、冻结和流水线接口 |

### 4.2 组件选择与登记

以 `VLMModel` 为例，视觉编码器、投影层和文本解码器通过不同位置接入：

| 新增内容 | 接入位置 | 配置如何选择 |
| --- | --- | --- |
| 视觉编码器 | `vision/vision_model.py` 的 `VISION_ENCODER_MAPPINGS` | `image_encoder.vision_encoder.model_id` |
| 视觉 layer spec | `common/module_spec/get_layer_spec.py` 的 `vit_layer_specs` | 视觉编码器 `model_id` |
| 投影层 | `vision/vision_model.py` 的 `VISION_PROJECTION_MAPPINGS` | `image_encoder.vision_projector.model_id` |
| 文本 layer spec | `get_layer_spec.py` 的 `llm_layer_specs` | `text_decoder.model_id` |
| 新组装类 | 所选入口的 `model_provider` | 由入口显式构建 |

顶层 `model_id` 主要作标识，不能代替子模块的查表键。`VLMModel` 的文本解码器使用 `MMGPTModel` 组装，再根据文本配置选择 layer spec 和相关分支。

新增 layer spec 时，在 `common/module_spec/` 实现返回 `ModuleSpec` 的函数，再在查表字典中登记。以下为接口骨架，层和子模块需按源模型定义补齐：

```python
from megatron.core.transformer.spec_utils import ModuleSpec


def get_xxx_layer_spec(config=None, is_vit=True, **kwargs) -> ModuleSpec:
    # 组合 attention、MLP、normalization 及相应并行层。
    ...


# 在 get_layer_spec.py 的对应字典中登记。
vit_layer_specs["xxx_vit"] = get_xxx_layer_spec
```

新视觉编码器应兼容 `VisionModel` 传入的构造参数：`config`、`transformer_layer_spec`、`pre_process`、`post_process` 和 `projector_config`，并支持相应的前向和 `set_input_tensor`。投影层构造接收 `config` 和 `submodules`。外层 `VisionModel` 按参数进行冻结，不要求每个编码器另写一套冻结流程。

例如 Qwen3-VL 使用 `qwen3vit` 选择视觉实现，`qwen3_lm` 选择文本 layer spec，并复用 `lnmlp` 投影层。其 DeepStack 和位置编码也涉及组装与文本模块分支，因此复用 layer spec 并不等于整条前向已完成适配。

### 4.3 新组装类的接口

需要新增组装类时，可参考以下骨架。构造和前向中的省略部分需由模型实现；是否复用原入口回调，按第 3 章检查。

```python
from mindspeed_mm.models.common.module import MultiModalModule


class XxxModel(MultiModalModule):
    def __init__(self, config):
        super().__init__(config=config)
        # 构建当前 stage 持有的子模块，记录首尾 stage 和模块存在标志。
        ...

    def set_input_tensor(self, input_tensor):
        # PP 场景下接收并分发上一 stage 的输出。
        ...

    def freeze(self, **kwargs):
        # 与入口冻结回调约定一致。
        ...

    def forward(self, **batch):
        # 输出 stage 返回所选入口要求的 loss；中间 stage 返回中间张量。
        ...
```

共享词嵌入与输出权重时，还需提供 `shared_embedding_or_output_weight` 等对应接口。输入 tensor 的布局、模态特征拼接和 stage 间传递格式要一致，不能只保证模块能够构造。

### 4.4 并行配置

TP、PP、CP 等基础并行能力来自 Megatron-LM。MindSpeed 在昇腾上适配这些能力，并提供融合算子、通信与计算重叠等优化。支持的并行方式和优化项见 [Megatron-LM README](https://github.com/NVIDIA/Megatron-LM/blob/main/README.md) 与 [MindSpeed README](https://gitcode.com/Ascend/MindSpeed/blob/master/README.md)。

并行规模和开关放在启动脚本的 `GPT_ARGS` 中，第 8 章给出了 TP、PP、CP 的传入方式。各子模块的分层放在 `model_<size>.json` 中：

| 并行方式 | 配置位置 | 配置要求 |
| --- | --- | --- |
| TP | `GPT_ARGS`：`--tensor-model-parallel-size` | 注意力头数、MLP 中间维度等需满足并行层的整除约束；GQA 还需核对 KV 头的切分方式。转换权重时，`tp_size` 与训练 TP 一致 |
| PP | `GPT_ARGS`：`--pipeline-model-parallel-size`；模型配置：各子模块的 `pipeline_num_layers` | 层数数组长度等于 PP，各项之和等于该子模块的 `num_layers`。视觉和文本模块分别配置，权重转换采用相同分层 |
| CP | `GPT_ARGS`：`--context-parallel-size`、`--context-parallel-algo` | 算法可选 `ulysses_cp_algo`、`megatron_cp_algo` 或 `hybrid_cp_algo`，需与所用 attention 实现、序列切分、位置编码和 loss 处理匹配 |
| SP | `GPT_ARGS`：`--sequence-parallel` | 沿 TP 组切分序列，要求 TP 大于 1；视觉 token 的补齐、聚合和裁剪需与 SP 路径一致 |
| VPP | `GPT_ARGS`：`--virtual-pipeline-model-parallel-size`；模型配置：二维 `pipeline_num_layers` | 外层对应 VPP，内层对应 PP，各项之和等于子模块总层数。使用仓内非均匀分层时，还需设置 `export VP_SIZE=<VPP大小>`，与启动参数一致 |

同构并行下，`WORLD_SIZE` 需能被 `TP × PP × CP` 整除，剩余维度为 DP。SP 和 VPP 不增加独立的设备维度，DP 和 batch 的计算见 6.3。

`get_model_config` 将全局并行参数写入子模块配置；子模块中显式填写的同名字段优先。常规同构并行在启动脚本中统一设置 TP、PP、CP，避免子模块值与全局进程组不一致。PP/VPP 分层的读取见 [vlm_model.py](../../../../mindspeed_mm/models/vlm_model.py) 中的 `_build_image_encoder_model` 和 `_build_text_decoder_model`。

Ulysses 要求注意力头数能被 `TP × CP` 整除，多模态模型需分别检查视觉和文本模块。混合 CP 还需配置 `--ulysses-degree-in-cp`，并保证它能整除 CP。算法限制和配置示例见 [Ulysses](../../features/parallel/ulysses.md)、[Ring Attention](../../features/parallel/ringAttention.md) 和 [混合序列并行](../../features/parallel/unified_SP.md)；SP 和 VPP 见 [TP-SP](../../features/parallel/tp_sp.md) 与 [虚拟流水线并行](../../features/parallel/virtual_pipeline_parallel.md)。

新增并行配置后，需检查各 rank 的输入布局、位置编码、loss 和梯度。例如 Qwen3-VL 的 [qwen3vl_vit_model.py](../../../../mindspeed_mm/models/vision/vision_encoders/qwen3vl_vit_model.py) 在 TP 大于 1 时补齐视觉 patch，在 SP 分支聚合后裁剪。验证时应包含需要补齐的样本，仅用 patch 数恰好整除的样本无法覆盖这条路径。

### 4.5 参数冻结

[pretrain_vlm.py](../../../../pretrain_vlm.py) 的 `_apply_freezing` 读取视觉编码器、视觉投影层和音频编码器的 `freeze` 字段，再调用 `VLMModel.freeze`。冻结文本模块需额外实现入口逻辑。

核对冻结结果时，检查实际参数的 `requires_grad`。例如 Qwen3-VL 冻结视觉塔后，仍可能保留位置嵌入或 DeepStack 参数可训练，具体处理见 [vision_model.py](../../../../mindspeed_mm/models/vision/vision_model.py) 的 `freeze` 和 `Qwen3VLViT.unfreeze_param_names`。

## 5. 数据接入

### 5.1 数据集与 dataloader 构建

Megatron 后端通过 `mindspeed_mm/data/` 下的函数构建数据集和 dataloader。

| 配置项 | 构建位置与作用 |
| --- | --- |
| `dataset_param.dataset_type` | `build_mm_dataset` 选择数据集构建分支 |
| `dataloader_param.dataloader_mode` | `build_mm_dataloader` 选择 dataloader 分支 |
| `collate_param.model_name` | sampler 路径从 `DATA_COLLATOR` 查找 collator |

新增数据集时，可在 `mindspeed_mm/data/datasets/` 实现 dataset 或工厂函数，并在 `data/__init__.py` 的 `build_mm_dataset` 中增加对应分支。分支负责将配置转成构造参数，例如：

```python
def build_xxx_dataset(basic_param, preprocess_param, dataset_param):
    return XxxDataset(
        data_path=basic_param["dataset"],
        processor_path=preprocess_param["model_name_or_path"],
    )
```

下面摘录 [pretrain_vlm.py](../../../../pretrain_vlm.py) 中 `train_valid_test_datasets_provider` 的数据构建部分。`build_mm_dataset` 和 `build_mm_dataloader` 定义在 [data 包](../../../../mindspeed_mm/data/__init__.py)：

```python
datasets = build_mm_dataset(data_config.dataset_param)
build_dataloader = partial(
    build_mm_dataloader,
    dataloader_param=data_config.dataloader_param,
    process_group=mpu.get_data_parallel_group(),
    dataset_param=data_config.dataset_param,
    consumed_samples=args.consumed_train_samples,
)
```

随后按当前入口约定，构建训练、验证和测试 dataloader，并返回相应迭代对象。DP process group 决定样本分配，`consumed_samples` 用于恢复数据位置。也可以直接复用源仓 Dataset/DataLoader，但必须补齐分布式采样、TP 副本一致性和续训偏移。

### 5.2 模板与 collator

对话模板在 `data/data_utils/func_utils/template.py` 中通过 `_register_template` 登记，多模态占位符展开由 `mm_plugin.py` 中相应实现处理。已有模板满足需求时优先复用。

新 collator 在 `data/dataloader/data_collator.py` 的 `DATA_COLLATOR` 中登记。下面是 sampler 路径的接口示意，具体参数以所选 dataloader 分支为准：

```python
class XxxCollator:
    def __init__(self, dataset_param=None, ignore_pad_token_for_loss=True, **kwargs):
        ...

    def __call__(self, features):
        # 返回可展开传入 model.forward 的 batch 字典。
        ...


DATA_COLLATOR["xxx"] = XxxCollator
```

`collate_param` 中除 `model_name` 外的字段会用于构造对应 collator，部分分支还会注入 `dataset_param` 等参数。不要将一种 dataloader 分支的构造签名直接套用到另一种。

### 5.3 batch 与模型输入

`get_batch` 的输出通过 `model(**batch)` 传入模型，字段名、形状、dtype 和语义都应与 `forward` 匹配。例如图文模型常见 `input_ids`、`labels`、`pixel_values` 和 `image_grid_thw`；其他模态按对应入口适配。

当前 VLM 入口只搬运顶层 tensor 或 tensor list，浮点 tensor 按 `params_dtype` 转换，整型保持整型。复杂嵌套结构需要在 collator 或入口中额外处理。字段改名可放在 `get_batch`，模态组织与补齐通常放在数据预处理或 collator 中。

## 6. 配置

### 6.1 配置职责

案例通常放在 `examples/<model_name>/`，包括模型配置、数据配置和启动脚本：

```text
examples/<model_name>/
├── model_<size>.json
├── data_<size>.json
└── finetune_<model_name>_<size>.sh
```

| 内容 | 职责 / 传入方式 |
| --- | --- |
| 模型配置 | 结构、组件 ID、分层与冻结设置，使用 `--mm-model` |
| 数据配置 | 数据构建、预处理和 collator 参数，使用 `--mm-data` |
| 工具配置 | profiling 等配置，使用 `--mm-tool`，可参考 `mindspeed_mm/tools/tools.json` |
| 训练参数 | 并行规模、batch、优化器、学习率和加载保存路径等，由启动脚本传入 |

JSON 是本文采用的形式；部分入口也支持 YAML。选择配置格式时，应确认入口解析方式，不能直接复制其他后端的顶层字段。

### 6.2 模型与数据配置示例

以下是组件选择的**字段摘录**，以 Qwen3-VL-8B 为例，不是完整的可运行模型配置。其余结构参数需按原始模型和组件接口补齐：

```json
{
  "model_id": "qwen3_vl",
  "image_encoder": {
    "vision_encoder": {
      "model_id": "qwen3vit",
      "num_layers": 27,
      "hidden_size": 1152,
      "pipeline_num_layers": [27],
      "deepstack_visual_indexes": [8, 16, 24]
    },
    "vision_projector": {"model_id": "lnmlp"}
  },
  "text_decoder": {
    "model_id": "qwen3_lm",
    "num_layers": 36,
    "hidden_size": 4096,
    "pipeline_num_layers": [36],
    "qk_layernorm": true
  },
  "patch": {"bridge_patch": false}
}
```

数据配置的基础骨架如下，具体字段由选中的数据集与 collator 读取：

```json
{
  "dataset_param": {
    "dataset_type": "<dataset_type>",
    "preprocess_parameters": {
      "model_name_or_path": "<tokenizer_or_processor_path>"
    },
    "basic_parameters": {
      "dataset_dir": "<data_root>",
      "dataset": "<train_data_path>"
    }
  },
  "dataloader_param": {
    "dataloader_mode": "sampler",
    "sampler_type": "BaseRandomBatchSampler",
    "collate_param": {"model_name": "<collate_name>"},
    "shuffle": true
  }
}
```

`huggingface` 分支由 [qwen2vl_dataset.py](../../../../mindspeed_mm/data/datasets/qwen2vl_dataset.py) 中的 `get_qwen2vl_dataset` 构建，配置时需补齐以下字段：

- 模板填写在 `basic_parameters.template`，读取位置为 [template.py](../../../../mindspeed_mm/data/data_utils/func_utils/template.py) 的 `get_template_and_fix_tokenizer`。
- 样本字段映射填写在 `dataset_param.attr`，由 [convert.py](../../../../mindspeed_mm/data/data_utils/func_utils/convert.py) 的 `DatasetAttr` 和 `align_dataset` 处理。
- 标注文件路径填写在 `basic_parameters.dataset`。`get_qwen2vl_dataset` 直接将其传给 `load_dataset(data_files=...)`，不与 `dataset_dir` 拼接。`dataset_dir` 用于补全样本内的模态文件路径，见 `DatasetConverter._find_media_files`。
- 截断长度取启动参数 `--seq-length`。`get_qwen2vl_dataset` 将其写入 `data_args.cutoff_len`，若在 `basic_parameters` 中填写 `cutoff_len`，会报错。

字段说明和样本示例见 [数据配置](../../reference/data_configuration.md)。

### 6.3 配置注意事项

- 子模块 `model_id` 与组件登记键一致，模型结构参数与原始权重一致。
- 模型分层、转换时的 TP/PP/VPP 设置与训练并行度一致。
- `vocab_size`、`seq_length`、精度、位置编码和特殊 token 与相应启动参数及数据处理一致。采用 `NullTokenizer` 时，实际 tokenizer/processor 路径在数据侧配置。
- 常规同构并行下，`DP = WORLD_SIZE / (TP × PP × CP)`，`GBS = MBS × 梯度累积次数 × DP`。更换并行度时，重新检查有效 batch。
- `freeze` 字段与实际可训练参数一致；变更模板或预处理参数后，重新检查缓存和样本内容。

## 7. 权重转换与检查点

### 7.1 选择加载方式

Megatron 模型与原始模型的参数名称、QKV/MLP 布局和并行切分可能不同。采用离线转换时，先将原始权重转换为与目标模型和并行配置匹配的 Megatron 格式。在线权重桥接需由对应模型实现。

已有转换器位于 `checkpoint/vlm_model/converters/`。Qwen3-VL 的 Megatron 后端使用 `Qwen3VLMegatronConverter`；Megatron-FSDP2 示例使用 `Qwen3VLConverter hf_to_dcp`，两者的权重格式不同。

### 7.2 新增转换器

以 VLM 为例，共享转换逻辑位于 `checkpoint/vlm_model/`，主要分工如下；其他模态参考相应转换器的参数和接口。

| 内容 | 作用 |
| --- | --- |
| 模型配置类 | 从原始配置提取层数、KV 头数、权重共享等转换信息 |
| `ops` | 权重重命名、QKV 合并、gate/up 合并等结构变换 |
| `tp_patterns` | 按实际并行层布局指定切分或复制规则 |
| `hf_to_mm` / `mm_to_hf` | 调用共享转换流程并写入目标格式 |
| `resplit` | 已有 Megatron 权重的重切分，由具体转换器决定是否支持 |

新转换器继承 `Converter`，在 `checkpoint/__init__.py` 导入以触发注册。下面给出方法骨架，内部映射和配置派生类需按模型实现：

```python
from checkpoint.common.converter import Converter
from checkpoint.vlm_model.config import (
    ConvertVppMMConfig, ConvertHFConfig, ConvertResplitConfig,
)


class XxxConverter(Converter):
    @staticmethod
    def hf_to_mm(cfg: ConvertVppMMConfig):
        # 按模型提取配置、构建 ops/tp_patterns，调用 hf_to_mm.convert_hf_to_mm。
        ...

    @staticmethod
    def mm_to_hf(cfg: ConvertHFConfig):
        # 按相同映射恢复完整参数，调用 mm_to_hf.convert_mm_to_hf。
        ...

    @staticmethod
    def resplit(cfg: ConvertResplitConfig):
        raise NotImplementedError("该转换器尚未实现重切分")
```

正向和反向接口使用不同配置类。模型特有字段需在对应派生配置中声明；如果反向流程也读取 `common_model_config`，不要假定它已由正向配置继承过来。切分规则应根据模型的 row/column parallel、GQA、门控 MLP 和共享权重布局确定，不能仅按名称猜测。

### 7.3 转换参数与检查

使用 VLM 共享转换框架时，正向转换命令通常采用以下形式。将占位符替换为对应转换器、权重路径、层数列表和 TP 大小：

```bash
mm-convert "<ConverterName>" hf_to_mm \
  --cfg.hf_config.hf_dir "<hf_model_path>" --cfg.mm_dir "<mm_model_path>" \
  --cfg.parallel_config.llm_pp_layers "<llm_pp_layers>" \
  --cfg.parallel_config.vit_pp_layers "<vit_pp_layers>" \
  --cfg.parallel_config.tp_size "<tp_size>"
```

`hf_to_mm` 的层数列表是二维结构，外层对应 VPP，不使用 VPP 时外层只有一项。例如 Qwen3-VL-8B 的 PP1 配置分别填写 `[[36]]` 和 `[[27]]`；`mm_to_hf` 的对应参数使用一维列表 `[36]` 和 `[27]`。其他模型按实际层数、模态和 stage 划分填写，命令说明见 [权重转换工具](../../tools/mm_convert.md)。

转换后先核对分片、参数键、形状和精度，再做权重往返检查。仅做重命名、合并和切分且不改变精度时，应检查数值是否保持一致。往返一致只能验证权重映射，还需通过模型前向和训练验证计算行为。

### 7.4 保存与恢复

| 参数 | 说明 |
| --- | --- |
| `--load` / `--save` | 检查点加载与保存根目录 |
| `--ckpt-format` | 选择实际加载保存格式，本文离线转换示例使用 `torch` |
| `--save-interval` | 检查点保存间隔 |
| `--no-load-optim` / `--no-load-rng` | 从预训练模型开始微调时可不加载优化器和 RNG |
| `--no-save-optim` / `--no-save-rng` | 控制是否省略优化器与 RNG 状态 |
| `--use-checkpoint-opt_param-scheduler` | 按检查点恢复调度器设置，注意参数中的下划线 |

从训练检查点继续时，应保存并恢复所需的优化器、RNG、调度器和数据位置，不能沿用只加载预训练权重的配置。模型结构、冻结范围和并行布局变化后，需先检查检查点兼容性；更换 TP/PP 时按转换器能力重切分，或重新从原始权重转换。

## 8. 启动脚本

下面沿用仓内训练脚本的组织方式，将分布式启动、训练、模型数据配置和输出参数分别放在 `DISTRIBUTED_ARGS`、`GPT_ARGS`、`MM_ARGS`、`OUTPUT_ARGS` 中。示例使用 `pretrain_vlm.py`，模型路径、词表、序列长度和训练参数需按实际情况填写。

```bash
#!/bin/bash
# 根据实际安装位置修改环境脚本路径
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
# 用于满足 Megatron 的参数校验
export CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export TASK_QUEUE_ENABLE=2
export COMBINED_ENABLE=1
export CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1200

NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
WORLD_SIZE=$((NPUS_PER_NODE * NNODES))

TP=1
PP=1
CP=1
MBS=1
GRAD_ACC_STEP=1
DP=$((WORLD_SIZE / TP / PP / CP))
GBS=$((MBS * GRAD_ACC_STEP * DP))

MM_MODEL="./examples/<model_name>/model_<size>.json"
MM_DATA="./examples/<model_name>/data_<size>.json"
MM_TOOL="./mindspeed_mm/tools/tools.json"
LOAD_PATH="./ckpt/<converted_model>"
SAVE_PATH="./checkpoints/<model_name>"
VOCAB_SIZE="<vocab_size>"
SEQ_LENGTH="<seq_length>"

DISTRIBUTED_ARGS="
    --nproc_per_node ${NPUS_PER_NODE} \
    --nnodes ${NNODES} \
    --node_rank ${NODE_RANK} \
    --master_addr ${MASTER_ADDR} \
    --master_port ${MASTER_PORT}
"

GPT_ARGS="
    --use-mcore-models \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --context-parallel-size ${CP} \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --tokenizer-type NullTokenizer \
    --vocab-size ${VOCAB_SIZE} \
    --seq-length ${SEQ_LENGTH} \
    --make-vocab-size-divisible-by 1 \
    --bf16 \
    --use-distributed-optimizer \
    --no-gradient-accumulation-fusion \
    --no-load-optim --no-load-rng \
    --num-workers 8 \
    --distributed-timeout-minutes 20 \
    --lr 1e-5 \
    --lr-decay-style cosine \
    --lr-warmup-fraction 0.1 \
    --weight-decay 0.0 \
    --clip-grad 0.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.999 \
    --adam-eps 1e-8 \
    --train-iters 10000 \
    --seed 42
"

MM_ARGS="
    --mm-model ${MM_MODEL} \
    --mm-data ${MM_DATA} \
    --mm-tool ${MM_TOOL}
"

OUTPUT_ARGS="
    --load ${LOAD_PATH} \
    --save ${SAVE_PATH} \
    --ckpt-format torch \
    --save-interval 1000 \
    --log-interval 1 \
    --eval-iters 0
"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs
torchrun $DISTRIBUTED_ARGS pretrain_vlm.py \
    $GPT_ARGS \
    $MM_ARGS \
    $OUTPUT_ARGS \
    --distributed-backend nccl \
    2>&1 | tee logs/train_${logfile}.log
```

在仓库根目录执行脚本。多机训练时，各节点保持相同的 `MASTER_ADDR`、`MASTER_PORT` 和 `NNODES`，分别设置 `NODE_RANK`，并按全局 `WORLD_SIZE` 计算 DP 和 GBS。

TP、PP、CP、数据加载进程数和训练超参均为示例取值。分布式优化器和梯度累积融合开关沿用仓内常见配置，可按模型与环境调整；SP、Flash Attention、重计算、通信重叠及模型专用融合算子应参照所选组件和对应案例补充。

完整参数和环境变量说明见 [训练参数](../../reference/training_arguments.md)、[环境变量](../../reference/environment_variables.md)。

## 9. 运行

完成模型、数据、配置、权重转换和启动脚本后，在仓库根目录执行对应脚本：

```bash
bash "examples/<model_name>/finetune_<model_name>_<size>.sh"
```

先通过短跑确认权重加载、前向、反向和参数更新正常。进一步的精度检查可参考 [模型迁移中的精度对齐](./fsdp2_model_migration_guide_old.md#精度对齐)，性能优化参考 [性能调优](../tuning/performance_tuning.md)。
