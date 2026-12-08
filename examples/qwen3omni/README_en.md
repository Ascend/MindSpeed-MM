# Qwen3_Omni User Guide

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
  - [Weight Conversion](#2-weight-conversion)
- [Dataset Preparation and Processing](#dataset-preparation-and-processing)
  - [Dataset Download](#1-dataset-download-using-the-coco2017-dataset-as-an-example)
  - [Mixed Dataset Processing](#2-mixed-dataset-processing-using-llava-instruct-150k-as-an-example)
- [Fine-Tuning](#fine-tuning)
  - [Preparation](#1-preparation)
  - [Parameter Configuration](#2-parameter-configuration)
  - [Start Fine-Tuning](#3-start-fine-tuning)
- [Fine-Tuning with Tool-Call Data](#4-fine-tuning-with-tool-call-data)
- [Environment Variable Declaration](#environment-variable-declaration)
- [Notes](#notes)

## Version Description

### Reference Implementation

```shell
url=https://github.com/huggingface/transformers.git
commit_id=7a833d1
```

### Change Log

2025.11.13: First support for the Qwen3-Omni model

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
git clone https://gitcode.com/Ascend/MindSpeed-MM.git
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
git checkout core_v0.12.1
cp -r megatron ../MindSpeed-MM/
cd ..
cd MindSpeed-MM
mkdir logs data ckpt

# Install the acceleration library
git clone https://gitcode.com/Ascend/MindSpeed.git
cd MindSpeed
# checkout commit from MindSpeed core_r0.12.1
git checkout d76dbddd

# Install MindSpeed and its dependencies
pip install -e .
cd ..
# Install MindSpeed MM and its dependencies
pip install -e .

# Install the new version of transformers (which supports the qwen3omni model)
git clone https://github.com/huggingface/transformers.git
cd transformers
git checkout 7a833d1
pip install -e .
pip install accelerate==1.11.0 librosa==0.11.0 datasets==4.0.0
```

---

<a id="jump2"></a>

## Weight Download and Conversion

<a id="jump2.1"></a>

### 1. Weight Download

Download the corresponding model weights from Hugging Face.

> [!NOTE]
>
> If you cannot access the Hugging Face community to download resources, it is recommended to download from ModelScope. Pay attention to the correctness and security of the files to be downloaded.

- Model address: [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/collections/Qwen/qwen3-omni)

Save the downloaded model weights to the local `ckpt/hf_path/Qwen3-Omni-30B-A3B-Instruct` directory.

#### Special Notes

After downloading the weights, modify the `ckpt/hf_path/Qwen3-Omni-30B-A3B-Instruct/config.json` file in the weight path, and change `enable_audio_output` from `true` to `false`.

<a id="jump2.2"></a>

### 2. Weight Conversion

When fine-tuning with multiple devices, gradient communication issues occur. MindSpeed MM has modified the MoE implementation in transformers, so the original pre-trained weights need to be converted:

```shell
mm-convert ExpertMergeDcpConverter hf_to_dcp \
  --hf_dir "ckpt/hf_path/Qwen3-Omni-30B-A3B-Instruct" \
  --save_dir "ckpt/convert_path/Qwen3-Omni-30B-A3B-Instruct"
```

In addition, add the `--init-model-with-meta-device` parameter to `GPT_ARGS` in `examples/qwen3omni/finetune_qwen3omni.sh`.

After training is complete, the weights saved in the `SAVE_PATH` directory can be converted to the Hugging Face format:

```shell
mm-convert ExpertMergeDcpConverter dcp_to_hf \
  --hf_dir "ckpt/hf_path/Qwen3-Omni-30B-A3B-Instruct" \
  --dcp_dir "save_dir/iter_000xx" \
  --save_dir "ckpt/dcp_to_hf/Qwen3-Omni-30B-A3B-Instruct"
```

Here, `--hf_dir` indicates the path of the original Hugging Face weights, `--dcp_dir` indicates the save path of the fine-tuned weights, where `iter_000xx` in the path indicates the weight saved at step xx, and `--save_dir` indicates the save path of the converted Hugging Face weights.

 ---
<a id="jump3"></a>

## Dataset Preparation and Processing

<a id="jump3.1"></a>

### 1. Dataset Download (Using the COCO2017 Dataset as an Example)

(1) You need to download the COCO2017 dataset [COCO2017](https://cocodataset.org/#download) yourself and extract it to the `./data/COCO2017` folder in the project directory.

(2) Obtain the annotation file of the image dataset ([LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/tree/main)) and download it to the `./data/` path.

(3) Run the data conversion script `python mindspeed_mm/fsdp/tools/data_tool/llava_instruct_2_mllm_demo_format.py`. After the conversion, the reference data directory structure is as follows:

   ```shell
   $playground
   ├── data
       ├── COCO2017
           ├── train2017

       ├── llava_instruct_150k.json
       ├── mllm_format_llava_instruct_data.json
       ...
   ```

---
Multiple datasets separated by `,` (note: do not add spaces) can currently be read. The configuration method is the `dataset_param->basic_parameters->dataset` field 
in `data.json`:
Change `"./data/mllm_format_llava_instruct_data.json"` to `"./data/mllm_format_llava_instruct_data.json,./data/mllm_format_llava_instruct_data2.json"`.

Also note the `dataset_param->basic_parameters->max_samples` configuration in `data.json`, which limits data reading to `max_samples` entries, so that functionality can be verified quickly. For formal training, remove this parameter to read all the data.

<a id="jump3.2"></a>

### 2. Mixed Dataset Processing (Using LLaVA-Instruct-150K as an Example)

The framework now supports pure-text/mixed data (mixed training on data with and without images).

When constructing data, the `image` key must be kept for data that contains images.

```python
{
  "id": your_id,
  "image": your_image_path,
  "conversations": [
      {"from": "human", "value": your_query},
      {"from": "gpt", "value": your_response},
  ],
}
```

When constructing data, the `image` key can be removed for pure-text data.

```python
{
  "id": your_id,
  "conversations": [
      {"from": "human", "value": your_query},
      {"from": "gpt", "value": your_response},
  ],
}
```

<a id="jump4"></a>

## Fine-Tuning

<a id="jump4.1"></a>

### 1. Preparation

Before configuring the scripts, complete the preparatory work, including **environment installation**, **weight download and conversion**, and **dataset preparation and processing**. For details, see the corresponding sections.

<a id="jump4.2"></a>

### 2. Parameter Configuration

[Data Directory Configuration]

Modify the dataset paths in `data.json` according to the actual situation, including fields such as `model_name_or_path`, `dataset_dir`, and `dataset`.

Example: if the data and its corresponding json are both in the `/home/user/data/` directory, and the json file is `/home/user/data/video_data_path.json`, the configuration is as follows:
`dataset_dir` is set to `/home/user/data/`;
`dataset` is set to `./data/video_data_path.json`.
Note that `dataset` must be set to a relative path here.

Taking Qwen3Omni as an example, make the following modifications to `data.json`. Note that the weight path of `model_name_or_path` is the path before conversion, that is, the original HF weight path.

**Note that `cache_dir` must not be configured as the same mounted directory on multiple nodes, to avoid conflicts caused by writing to the same file**.

```json
{
    "dataset_param": {
        "dataset_type": "huggingface",
        "preprocess_parameters": {
            "model_name_or_path": "./ckpt/hf_path/Qwen3-Omni-30B-A3B-Instruct",
            ...
        },
        "basic_parameters": {
            ...
            "dataset_dir": "./data",
            "dataset": "./data/mllm_format_llava_instruct_data.json",
            "cache_dir": "./data/cache_dir",
            ...
        },
        ...
    },
    ...
}
```

If you need to load a large amount of data, you can use streaming loading. Modify the `sampler_type` field in `data.json` and add the `streaming` field. (Note: With streaming loading, currently only `num_workers=0` is supported. Data is processed by a single process, performance may fluctuate, and resumable training is not supported.)

```json
{
    "dataset_param": {
        ...
        "basic_parameters": {
            ...
            "streaming": true
            ...
        },
        ...
    },
    "dataloader_param": {
        ...
        "sampler_type": "stateful_distributed_sampler",
        ...
    }
}

```

If you need to train on audio data, modify `attr`, set the `images` field to null, and set the `audios` field. The input audio sampling rate can be configured through the `audio_sampling_rate` field. During training, the audio is automatically resampled to 16kHz to adapt to Qwen3-Omni audio feature extraction.

```json
{
    "dataset_param": {
        ...
        "preprocess_parameters": {
            ...
            "audio_sampling_rate": 16000
            ...
        },
        ...
    },
    ...
    "attr": {
        ...
        "system": null,
        "images": null,
        "videos": null,
        "audios": "audios",
        ...
    }
}

```

If you need to support speech and video data and perform cross-modal fusion, set `use_audio_in_video` to `true`.

```json
{
    "dataset_param": {
        ...
        "preprocess_parameters": {
            ...
            "use_audio_in_video": true,
            ...
        },
        "attr": {
            ...
            "images": null,
            "videos": "videos",
            "audios": "audios",
            ...
        },
        ...
    },
    ...
}
```

If a communication TIMEOUT occurs when loading a large amount of data, add the `dataset_param.basic_parameters.preprocess_on_fly` field to `data.json` and set it to `true`.

[Sequence Parallelism Configuration]
If the sequence length of the training data is long, it is recommended to set `TASK_QUEUE_ENABLE` to `1` in `examples/qwen3omni/finetune_qwen3omni.sh`, and adjust the `SEQ_LEN` parameter according to the actual scenario (the example configuration is `262144`).

```shell
export TASK_QUEUE_ENABLE=1
SEQ_LEN=262144
```

Ulysses sequence parallelism is currently supported. For long sequence training, the CP feature needs to be enabled. To enable it, set `CP > 1` in `examples/qwen3omni/finetune_qwen3omni.sh`, for example:

```shell
CP=4
```

Ulysses sequence parallelism is used in the script.

```shell
    --context-parallel-algo ulysses_cp_algo
```

Note: if `CP > 1` but the audio sequence length does not exceed the CP size, the AuT module does not support Ulysses sequence parallelism.

[attn_implementation/layout Configuration]
  Different attention implementations can currently be selected for the audio, vision, and text modules. Specifically, modify the `attn_implementation` field in the `model.json` file. The currently supported combinations are listed in the following table.

  | Module| Supported FA and layout |
  | --- | --- |
  | AuT | `flash_attention_2`: `BNSD` |
  | AuT | `flash_attention_2`: `TND` |
  | AuT | `sdpa`: `BNSD` |
  | AuT | `eager`: `BNSD` |
  | ViT | `flash_attention_2`: `BNSD` |
  | ViT | `flash_attention_2`: `TND` |
  | ViT | `sdpa`: `BNSD` |
  | ViT | `eager`: `BNSD` |
  | LLM | `flash_attention_2`: `BNSD` |
  | LLM | `flash_attention_2`: `TND` |
  | LLM | `flash_attention_2`: `BSND` |
  | LLM | `sdpa`: `BNSD` |
  | LLM | `eager`: `BNSD` |

[activation_offload Configuration]
activation_offload can move the activations of the checkpoints generated during recomputation to the host, and asynchronously transfer them from the host back to the device during the backward pass, reducing the device memory occupied by activations. To configure it, set the `activation_offload` field to true in `model.json`.

[ChunkLoss Configuration]
See the [ChunkLoss documentation](../../docs/en/features/optimization/chunkloss.md).

[Model Saving/Loading and Log Configuration]

Configure the parameters of `examples/qwen3omni/finetune_qwen3omni.sh` according to the actual situation, including the loading and saving paths and the save interval `--save-interval` (note: the files saved by the distributed optimizer are large and take a long time, so set the save interval carefully).

```shell
...
# Weight loading path: the converted weights
LOAD_PATH="./ckpt/convert_path/Qwen3-Omni-30B-A3B-Instruct"
# Save path
SAVE_PATH="save_dir"
...
GPT_ARGS="
    ...
    --no-load-optim \  # Do not load the optimizer state; remove this line if you need to load it
    --no-load-rng \  # Do not load the random number state; remove this line if you need to load it
    --no-save-optim \  # Do not save the optimizer state; remove this line if you need to save it
    --no-save-rng \  # Do not save the random number state; remove this line if you need to save it
    ...
"
...
OUTPUT_ARGS="
    --log-interval 1 \  # Log interval
    --save-interval 5000 \  # Save interval
    --save $SAVE_PATH \ # Save path
"
```

Configure the `init_from_hf_path` parameter in `examples/qwen3omni/model.json` according to the actual situation. This parameter indicates the loading path of the initial weights.
Configure the `image_encoder.vision_encoder.freeze`, `image_encoder.vision_projector.freeze`, `audio_encoder.audio_encoder.freeze`, and `text_decoder.freeze` parameters in `examples/qwen3omni/model.json` according to the actual situation. These parameters indicate whether to freeze the `vision model` module, the `multi model projector` module, the `audio model` module, and the `language model` module, respectively.
Note: the number of network layers in the current `examples/qwen3omni/model.json` is an invalid configuration that has not passed verification. If you need to reduce the number of layers, modify the related configuration file `config.json` in the original HF path.

[Single-Node Running Configuration]

Configure the parameters of `examples/qwen3omni/finetune_qwen3omni.sh` as follows:

```shell
# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/cann/set_env.sh
# 16 devices on a single node can run the full layers
NPUS_PER_NODE=16
# To specify device 0 only, add export ASCEND_RT_VISIBLE_DEVICES=0
# and change NPUS_PER_NODE=1
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))
# You can change the number of steps to 5000
--train-iters 5000
```

[Multi-Node Running Configuration]

Configure the parameters of `examples/qwen3omni/finetune_qwen3omni.sh` as follows (the default configuration for performance scenarios is two-node running):

```shell
# Modify the ascend-toolkit path according to the actual situation
source /usr/local/Ascend/cann/set_env.sh
# Configure the distributed parameters according to the actual situation of the distributed cluster
export GLOO_SOCKET_IFNAME="Your SOCKET IFNAME" # Obtain it through ifconfig
# If the number of devices on a node is greater than 8, you need to specify the devices. To specify the first 8 devices, configure as follows
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NPUS_PER_NODE=8 # Number of devices per node; fill in according to the actual situation. For performance scenarios, 8 devices per node
MASTER_ADDR=<master_ip_address> # Must be changed to the IP address of the master node (cannot be localhost)
MASTER_PORT=6000 # Keep consistent across all nodes
NNODES=2 # Number of nodes in the cluster; fill in according to the actual situation
NODE_RANK=0 # RANK of the current node; multiple nodes must not be duplicated. The rank for the master node is 0, and the rank for other nodes can be 1, 2..
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))
# You can change the number of steps to 200
--train-iters 200
```

<a id="jump4.3"></a>

### 3. Start Fine-Tuning

Taking Qwen3-Omni as an example, start the fine-tuning training task.
Differences in the loss computation method have different impacts on the training effect. Before starting the training task, see the documentation on loss computation and choose an appropriate loss computation method (see [vlm_model_loss_calculate_type.md](../../docs/en/features/optimization/vlm_model_loss_calculate_type.md)).

```shell
cd MindSpeed-MM/
bash examples/qwen3omni/finetune_qwen3omni.sh
```

<a id="jump4.5"></a>

### 4. Fine-Tuning with Tool-Call Data

- Data organization format

```json
{
    "messages": [
        {
            "role": "system",
            "content": "You are a professional and efficient AI customer service agent. The current time of this conversation is: 14:30:00, June 15, 2024 (today is Saturday)."
        },
        {
            "role": "user",
            "content": "Hello, are you there<audio>"
        },
        {
            "role": "assistant",
            "content": "Hello, may I ask if this is Ms. Du?"
        },
        {
            "role": "user",
            "content": "Hello, yes, I am Ms. Du."
        },
        {
            "role": "assistant",
            "content": "Ms. Du, thank you for your confirmation. I am a staff member of the CDC. We noticed that you have not yet been vaccinated against the new influenza. For your health and public health safety, we recommend that you get vaccinated as soon as possible."
        },
        {
            "role": "user",
            "content": "I am in good health right now and do not want to get vaccinated for the time being."
        },
        {
            "role": "assistant",
            "content": "I understand your concern, but vaccination can not only effectively prevent infection but also protect the health of you and the people around you. Especially in the current epidemic situation, vaccination is very important."
        },
        {
            "role": "user",
            "content": "I am worried about adverse reactions after vaccination. Is it really safe?"
        },
        {
            "role": "assistant",
            "content": "Your concern is understandable. The new influenza vaccine has undergone strict safety testing and has high safety. There may be mild discomfort after vaccination, but most people get through it smoothly. In addition, after vaccination we will ask you to stay for observation for 30 minutes to ensure that any adverse reactions are handled in time."
        },
        {
            "role": "user",
            "content": "All right, after hearing what you said, I agree to get vaccinated."
        },
        {
            "role": "assistant",
            "content": "Thank you very much for your understanding and support. Our vaccination hours are Monday to Saturday, from 9:00 to 12:00 every morning and from 14:00 to 21:00 in the afternoon. You can choose a time that is convenient for you to come for vaccination."
        },
        {
            "role": "user",
            "content": "Then can I choose 3:00 PM on Wednesday?"
        },
        {
            "role": "tool_call",
            "content": "<tool_call>\n{\"name\": \"register_vaccine_appointment\", \"arguments\": {\"appointment_time\": \"3:00 PM on Wednesday\"}}\n</tool_call>"
        },
        {
            "role": "tool_response",
            "content": "{\"status\": \"success\", \"message\": \"Appointment succeeded\"}"
        },
        {
            "role": "assistant",
            "content": "OK, we have registered your vaccination appointment at 3:00 PM on Wednesday. Please bring your valid ID and go to the designated vaccination site on time. Thank you for your support for epidemic prevention and control."
        },
        {
            "role": "user",
            "content": "Thank you, I appreciate your hard work."
        },
        {
            "role": "assistant",
            "content": "You are welcome. It is our duty. Wish you good health, goodbye.",
            "id": "customer_service.polite_closing"
        }
    ],
    "audios": "/speeches/7_Katerina.wav",
    "tools": [
        "{\"type\": \"function\", \"function\": {\"name\": \"register_vaccine_appointment\", \"description\": \"Register the vaccination appointment of the user\", \"parameters\": {\"type\": \"object\", \"properties\": {\"appointment_time\": {\"type\": \"string\", \"description\": \"The vaccination time selected by the user\"}}, \"required\": [\"appointment_time\"]}}}"
    ]
}
```

 <font color='red'>Note that the data type of `tools` is `list[str]`</font>

- Modify `data.json`

```json
{
    "dataset_param": {
        ...
        "basic_parameters": {
            "template": "qwen3_omni_nothink"
        },
        "attr": {
          ...
            "system_tag": "system",
            "formatting": "multimodal_tool"
        }
    },
    ...
}
```

**Thinking Mode**

Change `basic_parameters.template` to `qwen3_omni` and set `enable_thinking: true` to use the thinking template.
The message role sequence and the 0/1 loss rules are the same as those in the nothink example above; the only difference is how the model template handles the reasoning content.
With the think template, the content of `tool_call`/`assistant` contains a `<think>...</think>` reasoning segment.

For detailed rules, see [Agentic SFT](../../docs/en/features/training_mode/agentic_sft.md).

---

<a id="jump10"></a>

## Environment Variable Declaration

| Environment Variable                       | Description                                                                 | Value Description                                                                                         |
|-------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| `ASCEND_SLOG_PRINT_TO_STDOUT` | Whether to enable log printing.                                                           | `0`: Disable log printing to the screen.<br>`1`: Enable log printing to the screen.                                                                   |
| `ASCEND_GLOBAL_LOG_LEVEL`     | Sets the log level of application logs and the log level of each module. Only debug logs are supported.                             | `0`: DEBUG level<br>`1`: INFO level<br>`2`: WARNING level<br>`3`: ERROR level<br>`4`: NULL level, no logs are output |
| `TASK_QUEUE_ENABLE`           | Controls the level of the task_queue operator delivery queue optimization.                                    | `0`: Disabled<br>`1`: Enable level-1 optimization.<br>`2`: Enable level-2 optimization.                                              |
| `COMBINED_ENABLE`             | Sets the combined flag. Setting it to 0 disables this function; setting it to 1 enables it, which is used to optimize scenarios of two non-consecutive combined operators. | `0`: Disabled<br>`1`: Enabled                                                                           |
| `CPU_AFFINITY_CONF`           | Controls the processor affinity of CPU-side operator tasks, that is, binds tasks to cores.                                    | `0` or not set: Core binding is not enabled<br>`1`: Enable coarse-grained core binding.<br>`2`: Enable fine-grained core binding.                                     |
| `HCCL_CONNECT_TIMEOUT`        | Limits the timeout interval of the socket connection establishment process between different devices.                                  | Must be configured as an integer in the range `[120,7200]`. The default value is `120`, in `s`.                                                     |
| `PYTORCH_NPU_ALLOC_CONF`      | Controls the behavior of the caching allocator.                                                          | `expandable_segments:<value>`: Enables the expandable segments function of the memory pool, that is, the virtual memory feature.                                            |
| `HCCL_EXEC_TIMEOUT`           | Controls the synchronous waiting time during execution between devices. Within this configuration time, each device process waits for other devices to complete communication synchronization.         | Must be configured as an integer in the range `[68,17340]`. The default value is `1800`, in `s`.                                                    |
| `ACLNN_CACHE_LIMIT`           | Configures the number of operator information entries cached on the host side by the single-operator execution API.                                  | Must be configured as an integer in the range `[1, 10,000,000]`. The default value is `10000`.                                                    |
| `TOKENIZERS_PARALLELISM`      | Controls the behavior of the tokenizer in the Hugging Face transformers library in a multi-threaded environment.    | `False`: Disable parallel tokenization.<br>`True`: Enable parallel tokenization.                                                            |
| `MULTI_STREAM_MEMORY_REUSE` | Configures the multi-stream memory reuse policy. | `0`: Disable multi-stream memory reuse.<br>`1`: Enable multi-stream memory reuse. Existing `recordStream` marks are erased through `eraseStream`. This mode holds a weak reference to the tensor and does not extend the tensor's lifetime.<br>`2`: Enable multi-stream memory reuse. `recordStream` marks are skipped. This mode holds a strong reference to the tensor and may extend the tensor's lifetime.<br>`3`: Further optimizes memory reuse based on mode `1`, so that `recordStream` marks can be erased even if the tensor is released in advance. |
| `NPU_ASD_ENABLE`   | Controls whether to enable the feature value detection function of TorchNPU | `0` or not set: Disable feature value detection.<br>`1`: Enable feature value detection. Only exception logs are printed without alarms.<br>`2`: Enable feature value detection and raise alarms.<br>`3`: Enable feature value detection and raise alarms, and the process data is also recorded in info-level logs on the device side. |
| `ASCEND_LAUNCH_BLOCKING`   | Controls whether to enable the synchronous mode when operators are executed. | `0`: Execute in asynchronous mode.<br>`1`: Force operators to run in synchronous mode.                                                               |
| `NPUS_PER_NODE`               | Configures the number of NPUs used on a compute node.                                                  | Integer value (such as `1` and `8`)                                                                            |

---

<a id="jump11"></a>

## Notes

‼️When fine-tuning with multiple devices, gradient communication issues occur. The MoE implementation in transformers needs to be rewritten. The rewriting method that requires weight conversion can deliver better performance, while other rewriting methods (for example, letting all experts participate in the forward computation) have poor performance.

‼️The project reserves two lines of code, `position_ids.to(torch.bfloat16)` and `self.rope_deltas = None`, in the file `mindspeed_mm/models/transformers/qwen3omni/modeling_qwen3_omni_moe.py`. **Their only purpose is to maintain precision alignment with LLaMA Factory**. Practical tests have verified that **removing these two lines of code** usually delivers better training results.
