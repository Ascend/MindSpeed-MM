#!/bin/bash
# 根据实际情况修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export NON_MEGATRON=true
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=2
export MULTI_STREAM_MEMORY_REUSE=2
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# cd to the repo root regardless of where the script is launched from, so that
# relative paths (trainer script / yaml / logs / plugin imports) resolve consistently
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MINDSPEED_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
echo "Changing working directory to ${MINDSPEED_ROOT}"
cd "${MINDSPEED_ROOT}"

logdir=logs/moss_tts_delay
mkdir -p $logdir
logfile=${logdir}/finetune_moss_tts_delay_$(date +%Y%m%d)_$(date +%H%M%S)
torchrun $DISTRIBUTED_ARGS mindspeed_mm/fsdp/train/trainer.py \
    examples/moss_tts/moss_tts_delay_config.yaml \
    2>&1 | tee ${logfile}.log
torchrun_rc=${PIPESTATUS[0]}
if [ "${torchrun_rc}" -ne 0 ]; then
    echo "Training failed (torchrun exit code ${torchrun_rc}). See ${logfile}.log" >&2
    exit "${torchrun_rc}"
fi

STEP_TIME=`grep "elapsed time per iteration" ${logfile}.log | awk -F 'elapsed time per iteration [(]ms[)]:' '{print$2}' | awk -F '|' '{print$1}' | head -n 200 | tail -n 100 | awk '{sum+=$1} END {if (NR != 0) printf("%.1f",sum/NR)}'`
GBS=`grep "global batch size" ${logfile}.log | awk -F 'global batch size:' '{print$2}' | awk -F '|' '{print$1}' | head -n 1 | awk '{print $1}'`
# 日志字段匹配失败时 awk 输出 "0.0"/"0" 而不是空串，仅判空会让 0 值进入除法
# 并触发 awk "division by zero"；要求两者均为正数后再计算吞吐。
is_positive_number() {
    awk -v v="$1" 'BEGIN { exit !(v ~ /^[0-9]+([.][0-9]+)?$/ && v + 0 > 0) }'
}
if is_positive_number "${STEP_TIME}" && is_positive_number "${GBS}"; then
    SAMPLES_PER_SECOND=`awk -v step="${STEP_TIME}" -v gbs="${GBS}" 'BEGIN{printf "%.3f\n", gbs*1000/step}'`
    echo "Elapsed Time Per iteration (ms): $STEP_TIME" | tee -a ${logfile}.log
    echo "Average Samples per Second: $SAMPLES_PER_SECOND" | tee -a ${logfile}.log
else
    echo "No training metrics found in ${logfile}.log" >&2
fi
