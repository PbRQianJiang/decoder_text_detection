#!/bin/bash

# 单个实验运行脚本
# 用于测试或运行单个模型和参数组合

# 参数解析
if [ $# -lt 2 ]; then
    echo "Usage: $0 <model> <dataset> [options]"
    echo "Models: llama3-7b, mixtral-8x7b, qwen3-8b"
    echo "Datasets: xsum, squad, writing, wmt16_de"
    echo "Options:"
    echo "  --baseline : Run baseline (temp=0.8, rep=1.0, do_sample)"
    echo "  --greedy : Run greedy decoding"
    echo "  --temp <value> : Set temperature"
    echo "  --rep <value> : Set repetition penalty"
    echo "  --beam <value> : Set beam size"
    echo "  --topp <value> : Set top-p"
    echo "  --topk <value> : Set top-k"
    exit 1
fi

MODEL=$1
DATASET=$2
shift 2

# 设置HuggingFace token
export HUGGINGFACE_HUB_TOKEN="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"
export HF_TOKEN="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"

# 默认参数
CACHE_DIR="/mnt/data/users/qian_jiang/models"
N_SAMPLES=500
DATA_DIR="data/prompts"
RESULTS_DIR="results"
LOG_DIR="logs"

# 根据模型调整批大小的函数
get_batch_size() {
    local model=$1
    case $model in
        "llama3-7b")
            echo 64  # 提高7B模型批大小
            ;;
        "mixtral-8x7b")
            echo 32  # 提高8x7B模型批大小
            ;;
        "qwen3-8b")
            echo 48  # Qwen3-8B模型批大小
            ;;
        *)
            echo 32  # 提高默认批大小
            ;;
    esac
}

# 创建目录
mkdir -p $DATA_DIR $RESULTS_DIR $LOG_DIR

# 首先确保prompts存在
if [ ! -f "$DATA_DIR/${DATASET}_prompts.json" ]; then
    echo "Generating prompts for $DATASET..."
    python src/generation/data_loader.py
fi

# 解析实验类型
if [ "$1" == "--baseline" ]; then
    EXP_NAME="${MODEL}_${DATASET}_baseline"
    EXTRA_ARGS="--do_sample --temperature 0.8 --repetition_penalty 1.0"
elif [ "$1" == "--greedy" ]; then
    EXP_NAME="${MODEL}_${DATASET}_greedy"
    EXTRA_ARGS="--repetition_penalty 1.0"
elif [ "$1" == "--temp" ]; then
    TEMP=$2
    EXP_NAME="${MODEL}_${DATASET}_temp${TEMP}"
    EXTRA_ARGS="--do_sample --temperature $TEMP --repetition_penalty 1.0"
elif [ "$1" == "--rep" ]; then
    REP=$2
    EXP_NAME="${MODEL}_${DATASET}_rep${REP}"
    EXTRA_ARGS="--do_sample --temperature 0.8 --repetition_penalty $REP"
elif [ "$1" == "--beam" ]; then
    BEAM=$2
    EXP_NAME="${MODEL}_${DATASET}_beam${BEAM}"
    EXTRA_ARGS="--num_beams $BEAM --repetition_penalty 1.0"
elif [ "$1" == "--topp" ]; then
    TOPP=$2
    EXP_NAME="${MODEL}_${DATASET}_topp${TOPP}"
    EXTRA_ARGS="--do_sample --top_p $TOPP --temperature 0.8 --repetition_penalty 1.0"
elif [ "$1" == "--topk" ]; then
    TOPK=$2
    EXP_NAME="${MODEL}_${DATASET}_topk${TOPK}"
    EXTRA_ARGS="--do_sample --top_k $TOPK --temperature 0.8 --repetition_penalty 1.0"
else
    # 默认使用baseline
    EXP_NAME="${MODEL}_${DATASET}_baseline"
    EXTRA_ARGS="--do_sample --temperature 0.8 --repetition_penalty 1.0"
fi

# 检查实验是否已完成（在构建命令之前检查，避免不必要的操作）
RESULT_FILE="$RESULTS_DIR/${EXP_NAME}.json"
if [ -f "$RESULT_FILE" ]; then
    echo "$(date): Experiment $EXP_NAME already completed, skipping..."
    echo "Result file exists: $RESULT_FILE"
    exit 0
fi

# 获取该模型的最佳批大小
MODEL_BATCH_SIZE=$(get_batch_size $MODEL)

# 构建命令
CMD="python src/generation/model_inference.py \
    --model $MODEL \
    --dataset $DATASET \
    --n_samples $N_SAMPLES \
    --batch_size $MODEL_BATCH_SIZE \
    --cache_dir $CACHE_DIR \
    --data_dir $DATA_DIR \
    --output_dir $RESULTS_DIR \
    --exp_name $EXP_NAME \
    $EXTRA_ARGS"

# 运行命令
echo "$(date): Running experiment: $EXP_NAME"
echo "Model: $MODEL"
echo "Dataset: $DATASET"
echo "Batch size: $MODEL_BATCH_SIZE"
echo "Parameters: $EXTRA_ARGS"
echo "Command: $CMD"

# 保存日志
LOG_FILE="$LOG_DIR/${EXP_NAME}.log"
echo "Log file: $LOG_FILE"

# 创建日志文件头部
echo "Command: $CMD" > "$LOG_FILE"
echo "Started at: $(date)" >> "$LOG_FILE"
echo "----------------------------------------" >> "$LOG_FILE"

# 执行并捕获退出状态
$CMD >> "$LOG_FILE" 2>&1
exit_status=$?

# 添加日志尾部
echo "----------------------------------------" >> "$LOG_FILE"
echo "Finished at: $(date)" >> "$LOG_FILE"
echo "Exit status: $exit_status" >> "$LOG_FILE"

if [ $exit_status -eq 0 ]; then
    echo "$(date): Experiment completed successfully"
    echo "Results saved to: $RESULTS_DIR/${EXP_NAME}.json"
    echo "SUCCESS: Experiment completed successfully" >> "$LOG_FILE"
else
    echo "$(date): Experiment FAILED with exit code $exit_status"
    echo "ERROR: Experiment failed with exit code $exit_status" >> "$LOG_FILE"
    echo "Check log file for details: $LOG_FILE"
    exit 1
fi
