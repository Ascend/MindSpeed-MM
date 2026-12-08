# MiniMax-H3 User Guide (FSDP2)

## Contents

- [Version Description](#version-description)
  - [Reference Implementation](#reference-implementation)
  - [Supported Scope](#supported-scope)
- [Environment Installation](#environment-installation)
- [Weight Download](#weight-download)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Task and Cache Format](#task-and-cache-format)
  - [Generate the Precomputed Cache](#generate-the-precomputed-cache)
- [Fine-Tuning](#fine-tuning)
  - [Configuration File](#configuration-file)
  - [Start Training](#start-training)
  - [Production Training Configuration](#production-training-configuration)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)
  - [GPU/NPU BF16 Backward Precision Notes](#gpunpu-bf16-backward-precision-notes)

## Version Description

### Reference Implementation

The DiT structure, weight naming, data preprocessing, and Flow Matching training semantics of MiniMax-H3 follow
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio).

```text
url=https://github.com/modelscope/DiffSynth-Studio.git
commit_id=0ad850953156c028c6334ea8c17c50032a1ef169
```

Model weights are from [MiniMax/MiniMax-H3](https://modelscope.cn/models/MiniMax/MiniMax-H3).

### Supported Scope

The current implementation uses the MindSpeed MM FSDP2 backend for full-parameter DiT fine-tuning and does not include
online training of the text encoder, Video VAE, and Audio VAE. Training data must first be encoded into
`.pth` caches by DiffSynth-Studio.

| Task | Conditional Input | Transformer | Configuration File | Launch Script |
| --- | --- | --- | --- | --- |
| T2VA | prompt | `FL2VA/transformer` | `minimax_h3_t2va.yaml` | `finetune_minimax_h3_t2va.sh` |
| FL2VA | prompt, first frame, last frame | `FL2VA/transformer` | `minimax_h3_fl2va.yaml` | `finetune_minimax_h3_fl2va.sh` |
| Ref2VA | prompt, image/video/audio reference | `Ref2VA/transformer` | `minimax_h3_ref2va.yaml` | `finetune_minimax_h3_ref2va.sh` |

## Environment Installation

First install the matching versions of Ascend Driver, CANN, PyTorch, and TorchNPU according to the [MindSpeed MM Installation Guide](../../docs/en/guides/installation/install_guide.md).

```bash
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd MindSpeed-MM
bash scripts/install.sh --msbranch master
```

If the installation script detects that torch/TorchNPU already exist in the environment and their versions differ
from the target versions, it interactively asks whether to reinstall (`Reinstall PyTorch? (y/n)`, `Reinstall torch_npu
...? (y/n)`). If the current PyTorch and TorchNPU already match the driver and CANN as described in the installation guide,
choose `n` to skip reinstallation to avoid a CANN mismatch after overwriting; or append `-n` to skip all prompts.

Generating the MiniMax-H3 precomputed cache also requires DiffSynth-Studio. Install the dependencies according to the
DiffSynth-Studio installation guide. (For details, refer to the scripts under "DiffSynth-Studio/examples/minimax_h3/model_training".)

## Weight Download

T2VA and FL2VA share the FL2VA weights, and Ref2VA uses the Ref2VA weights, so the three example YAML files only need
the two weight sets of FL2VA and Ref2VA. The following command downloads both weight sets at once to the
`./checkpoints/MiniMax-H3` directory referenced by default in the example YAML files:

```bash
python -m pip install modelscope
modelscope download \
  --model MiniMax/MiniMax-H3 \
  --local_dir ./checkpoints/MiniMax-H3 \
  --include 'FL2VA/**' 'Ref2VA/**' LICENSE README.md
```

The core directories required for training are as follows:

```text
checkpoints/MiniMax-H3/
├── FL2VA/
│   ├── transformer/
│   ├── text_encoder/
│   ├── video_vae/
│   ├── audio_vae/
│   └── processor/
└── Ref2VA/
    ├── transformer/
    ├── text_encoder/
    ├── video_vae/
    ├── audio_vae/
    └── processor/
```

During MindSpeed MM training, only the corresponding `transformer` directory is read. The other components are used
by DiffSynth-Studio in the data preprocessing stage.

## Dataset Preparation and Processing

### Task and Cache Format

The supervised targets of all three tasks are the target video and its synchronized audio; only the conditional inputs differ.

| Task | Metadata | Task feature in the precomputed cache |
| --- | --- | --- |
| T2VA | CSV | No keyframe or reference anchor |
| FL2VA | CSV | Contains the first/last frame condition `keyframe_cond_anchor` |
| Ref2VA | JSON | Contains the visual/audio reference rows in `ref_blocks` |

The CSV files of T2VA and FL2VA require at least the following fields:

```csv
video,prompt,input_audio
videos/example.mp4,"A person is speaking.",videos/example.mp4
```

Ref2VA uses JSON metadata, and `references` supports `image`, `video`, `audio`, and
`video_audio`:

```json
[
  {
    "video": "videos/example.mp4",
    "input_audio": "videos/example.mp4",
    "prompt": "A person is speaking.",
    "references": [
      {"type": "image", "image": "references/example.png"},
      {
        "type": "video_audio",
        "video": "references/example.mp4",
        "audio": "references/example.mp4"
      }
    ]
  }
]
```

MiniMax-H3 uses 24 FPS. The video height and width must be multiples of 32, and the frame count must satisfy
`17n+5`. The cache must be regenerated after changing the task, resolution, or frame count.

### Generate the Precomputed Cache

Use `sft:data_process` of DiffSynth-Studio to generate the cache. The three entry scripts below are located in the
DiffSynth-Studio repository and are used to generate the cache of the corresponding task.

```text
examples/minimax_h3/model_training/full/MiniMax-H3-T2VA.sh
examples/minimax_h3/model_training/full/MiniMax-H3-FL2VA.sh
examples/minimax_h3/model_training/full/MiniMax-H3-Ref2VA.sh
```

You can also directly call the unified training entry of DiffSynth-Studio and set:

- `--task sft:data_process`;
- `--model_id_with_origin_paths` to point to the text encoder, Video VAE, and Audio VAE of the corresponding task;
- T2VA uses `--extra_inputs input_audio`;
- FL2VA uses `--extra_inputs input_audio,input_image,end_image`;
- Ref2VA uses `--extra_inputs input_audio,references` and the Ref2VA processor.

The cache directory structure may contain rank subdirectories. MindSpeed MM reads all `.pth` files recursively in
path order.

```text
data/minimax_h3/t2va_cache/
├── 0/
│   ├── 0.pth
│   └── 1.pth
└── 1/
    ├── 0.pth
    └── 1.pth
```

## Fine-Tuning

### Configuration File

The three example configurations are used for functional and numerical verification with 8 devices on a single node
and 50 optimizer steps. They use BF16 forward, FP32 gradient reduction, AdamW, a fixed data order, and fixed random inputs.

| Configuration Item | T2VA | FL2VA | Ref2VA |
| --- | ---: | ---: | ---: |
| `dit_num_layers` | 1 | 5 | 5 |
| `ulysses_parallel_size` | 1 | 2 | 2 |
| `gradient_accumulation_steps` | 1 | 2 | 2 |
| `dataset_repeat` | 4 | 4 | 40 |
| 8-device global batch | 8 | 8 | 8 |

Before running, make sure the following paths in each YAML file match the local assets.

| Configuration Item | Description |
| --- | --- |
| `data.dataset_param.basic_parameters.dataset_dir` | Directory of the `.pth` caches generated by DiffSynth-Studio |
| `model.model_name_or_path` | Transformer directory containing `config.json` |
| `training.load` | Directory of the initial HF transformer weights, which should be the same as `model_name_or_path` |

### Start Training

Select one task and run it from the MindSpeed MM repository root:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPUS_PER_NODE=8

bash examples/minimax_h3/finetune_minimax_h3_t2va.sh
# bash examples/minimax_h3/finetune_minimax_h3_fl2va.sh
# bash examples/minimax_h3/finetune_minimax_h3_ref2va.sh
```

Before launching, the script checks the configuration file. Training logs are written to `logs/train_*.log` by
default. You can override the configuration and log directory through environment variables:

```bash
CONFIG_PATH=examples/minimax_h3/minimax_h3_ref2va.yaml \
LOG_DIR=logs/minimax_h3_ref2va \
bash examples/minimax_h3/finetune_minimax_h3_ref2va.sh
```

For multi-node training, set `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`. After the parallel configuration changes,
the data parallel size and the gradient accumulation steps need to be recalculated to keep the expected global batch.

### Production Training Configuration

The example YAML files keep the layer reduction and determinism settings, which are suitable for quick verification but are
not recommended as production long-run training configurations. For production training, copy the corresponding YAML and adjust it according to the training goal:

```yaml
data:
  dataset_param:
    basic_parameters:
      dataset_repeat: 1
  dataloader_param:
    shuffle: true

model:
  dit_num_layers: 50
  # Remove loss_replay_seed

training:
  train_iters: 1000
  clip_grad: 1.0
  save: ./outputs/minimax_h3/checkpoints
  save_format: dcp
  save_interval: 100
  no_save_optim: false
  no_save_rng: false
```

`dit_num_layers` should be consistent with the training goal. The complete MiniMax-H3 transformer contains 50 DiT
blocks. Layer reduction is only used for development verification under limited resources.

## Environment Variable Declaration

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `ASCEND_ENV` | CANN environment initialization script | `/usr/local/Ascend/ascend-toolkit/set_env.sh` |
| `ASCEND_RT_VISIBLE_DEVICES` | List of NPUs visible to the current process | `0,1,2,3,4,5,6,7` |
| `NPUS_PER_NODE` | Number of training processes per node | `8` |
| `NNODES` | Number of nodes | `1` |
| `NODE_RANK` | Index of the current node | `0` |
| `MASTER_ADDR` | Address of the master node | `localhost` |
| `MASTER_PORT` | torchrun rendezvous port | `6000` |
| `CONFIG_PATH` | Path of the training YAML | Default YAML of the corresponding task |
| `LOG_DIR` | Training log directory | `logs` |
| `HCCL_DETERMINISTIC` | Switch for deterministic HCCL computation | `True` |
| `PYTORCH_NPU_ALLOC_CONF` | Memory allocation configuration of torch-npu | `expandable_segments:True` |

## Notes

- T2VA and FL2VA must load the FL2VA transformer, and Ref2VA must load the Ref2VA transformer.
- The caches of the three tasks cannot be mixed, and caches of different shapes should use different directories.
- `model.model_name_or_path` and `training.load` should point to the same initial transformer weights.
- When `ulysses_parallel_size > 1`, `flash_attention_2` is required.
- Training loads caches with `torch.load(weights_only=True)`, so a cache may only contain tensors and native Python
  scalars/containers; old Ref2VA caches with PIL objects or other custom classes must be regenerated by the trusted
  DiffSynth-Studio pipeline, and the loader never falls back to unrestricted deserialization; use trusted artifacts only.
- Do not remove the `.float()` in the AdaLN modulation function or move it after `index_select`. This changes the
  accumulation precision of the BF16 backward pass for repeated indices and causes the GPU/NPU training trajectories to diverge.
- The `loss_replay_seed`, `shuffle=false`, and `clip_grad=0` in the example configurations are used for deterministic
  verification, and production training should be reconfigured according to the actual task.

### GPU/NPU BF16 Backward Precision Notes

The AdaLN modulation of MiniMax-H3 uses `index_select` to select the parameter rows corresponding to the tokens from
`shift`, `scale`, and `gate`. The forward stage is a gather; the backward stage needs to perform index-add reduction on
the gradients corresponding to the repeated indices. For BF16 inputs, the `index_select` backward of the NPU upcasts
to FP32 during the reduction, while the GPU usually accumulates in BF16, resulting in the following differences:

- The backward result of `NPU BF16` is close to that of `NPU FP32` and `GPU FP32`;
- The backward result of `GPU BF16` may be different;
- The differences mainly appear in training backward and optimizer updates, and forward inference is not affected by this backward reduction difference.

To keep the GPU/NPU training precision aligned, the AdaLN modulation path needs to convert the parameters to FP32
**before** `index_select` and restore the input dtype at the output. The current implementation should keep the following form:

```python
def _modulate_scale_shift(x, shift, scale, indices):
    return (
        x * (1.0 + scale.float().index_select(0, indices))
        + shift.float().index_select(0, indices)
    ).to(x.dtype)


def _modulate_gate(x, gate, other, indices):
    return (x + gate.float().index_select(0, indices) * other).to(x.dtype)
```

Here, `.float()` must be placed before `index_select` so that the backward reduction of repeated indices uses FP32
accumulation. It is not required to convert the entire DiT block, Attention, or inference pipeline to FP32.
