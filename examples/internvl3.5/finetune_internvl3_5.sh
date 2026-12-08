#!/bin/bash

set -eo pipefail

# Resolve model, data and configuration paths from the repository root.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MINDSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${MINDSPEED_ROOT}"

# Adjust the Ascend Toolkit path to your environment.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export NON_MEGATRON=true
export HCCL_CONNECT_TIMEOUT=1200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1

# Full HF model directory, linked as internvl at the repository root.
HF_PATH="ckpt/hf_path/InternVL3_5-30B-A3B-Instruct"

# Single-node, eight-NPU full-model configuration.
CONFIG_PATH="examples/internvl3.5/internvl3_5_config.yaml"

if [ ! -f "$HF_PATH/modeling_internvl_chat.py" ]; then
    echo "The HF_PATH is configured incorrectly. Please check."
    exit 1
fi

# Link the local HF model code for import.
if [ -L "./internvl" ]; then
    unlink internvl
fi
ln -s "$HF_PATH" ./internvl
echo "Create a soft link: internvl -> $HF_PATH"

# Override distributed launch settings through environment variables.
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6010}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}

DISTRIBUTED_ARGS="
    --nproc_per_node ${NPUS_PER_NODE} \
    --nnodes ${NNODES} \
    --node_rank ${NODE_RANK} \
    --master_addr ${MASTER_ADDR} \
    --master_port ${MASTER_PORT}
"

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs
torchrun ${DISTRIBUTED_ARGS} mindspeed_mm/fsdp/train/trainer.py \
    "$CONFIG_PATH" \
    2>&1 | tee logs/train_internvl3_5_${logfile}.log
