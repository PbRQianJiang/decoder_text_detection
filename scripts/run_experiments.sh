#!/bin/bash

# 实验批处理脚本
# 用于运行不同模型、数据集和解码参数的组合实验

# 设置环境
echo "$(date): Starting experiments..."

# 设置HuggingFace token
export HUGGINGFACE_HUB_TOKEN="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"
export HF_TOKEN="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"

# 全局错误追踪变量
GLOBAL_ERROR_COUNT=0
FAILED_EXPERIMENTS=()
TOTAL_EXPERIMENTS=0
SUCCESSFUL_EXPERIMENTS=0

# 定义错误日志文件
ERROR_LOG_FILE="$log_dir/global_errors.log"

# 获取脚本所在目录的绝对路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "Script directory: $SCRIPT_DIR"
echo "Project root: $PROJECT_ROOT"

# 切换到项目根目录
cd "$PROJECT_ROOT" || {
    echo "Error: Cannot change to project root directory: $PROJECT_ROOT"
    exit 1
}

# 创建必要的目录
exp_root="experiments"
data_dir="data/prompts"
results_dir="results"
log_dir="logs"

mkdir -p $exp_root $data_dir $results_dir $log_dir

# 初始化全局错误日志文件
ERROR_LOG_FILE="$log_dir/global_errors.log"
echo "$(date): Starting experiment batch..." > "$ERROR_LOG_FILE"
echo "----------------------------------------" >> "$ERROR_LOG_FILE"

# 添加信号处理，防止脚本被意外中断
cleanup() {
    echo "$(date): Script interrupted! Saving current state..." | tee -a "$ERROR_LOG_FILE"
    echo "$(date): Completed experiments: $SUCCESSFUL_EXPERIMENTS" | tee -a "$ERROR_LOG_FILE"
    echo "$(date): Failed experiments: ${FAILED_EXPERIMENTS[*]}" | tee -a "$ERROR_LOG_FILE"
    echo "$(date): Current working directory: $(pwd)" | tee -a "$ERROR_LOG_FILE"
    echo "$(date): Script was interrupted, but completed experiments are preserved" | tee -a "$ERROR_LOG_FILE"
    exit 1
}

# 捕获中断信号
trap cleanup SIGINT SIGTERM

# 定义实验参数
MODELS=("llama3-7b" "mixtral-8x7b" "qwen3-8b")
DATASETS=("xsum" "squad" "writing" "wmt16_de")
N_SAMPLES=125
BATCH_SIZE=16  # 批处理大小，根据显存情况调整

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

# 缓存目录
CACHE_DIR="/mnt/data/users/qian_jiang/models"

# 首先生成所有数据集的prompts
echo "$(date): Generating prompts for all datasets..."
#python src/generation/data_loader.py

# 添加环境测试功能
test_environment() {
    echo "$(date): Testing environment before starting experiments..." | tee -a "$ERROR_LOG_FILE"
    
    # 测试基本命令和目录
    echo "Testing basic environment:" | tee -a "$ERROR_LOG_FILE"
    
    if [ ! -f "$PROJECT_ROOT/src/generation/model_inference.py" ]; then
        echo "ERROR: model_inference.py not found!" | tee -a "$ERROR_LOG_FILE"
        return 1
    fi
    
    if [ ! -d "$CACHE_DIR" ]; then
        echo "WARNING: Cache directory doesn't exist: $CACHE_DIR" | tee -a "$ERROR_LOG_FILE"
        echo "Trying to create cache directory..." | tee -a "$ERROR_LOG_FILE"
        mkdir -p "$CACHE_DIR" 2>/dev/null || {
            echo "ERROR: Cannot create cache directory" | tee -a "$ERROR_LOG_FILE"
            return 1
        }
    fi
    
    # 测试Python环境
    if ! python -c "import torch; print(f'PyTorch version: {torch.__version__}')" 2>/dev/null; then
        echo "ERROR: PyTorch not available!" | tee -a "$ERROR_LOG_FILE"
        return 1
    fi
    
    # 测试GPU可用性
    if ! python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null; then
        echo "WARNING: CUDA may not be available" | tee -a "$ERROR_LOG_FILE"
    fi
    
    echo "Environment test completed successfully" | tee -a "$ERROR_LOG_FILE"
    return 0
}

# 运行环境测试
if ! test_environment; then
    echo "$(date): Environment test failed. Please fix the issues above before running experiments."
    echo "Check error log: $ERROR_LOG_FILE"
    exit 1
fi

# 函数：运行单个实验
run_experiment() {
    local model=$1
    local dataset=$2
    local exp_name=$3
    local extra_args=$4
    
    # 增加总实验数
    TOTAL_EXPERIMENTS=$((TOTAL_EXPERIMENTS + 1))
    
    # 检查实验是否已完成
    result_file="$results_dir/${exp_name}.json"
    if [ -f "$result_file" ]; then
        echo "$(date): Experiment $exp_name already completed, skipping..."
        echo "Result file exists: $result_file"
        SUCCESSFUL_EXPERIMENTS=$((SUCCESSFUL_EXPERIMENTS + 1))
        return 0
    fi
    
    # 获取该模型的最佳批大小
    model_batch_size=$(get_batch_size $model)
    
    echo "$(date): Running experiment: $exp_name"
    echo "Model: $model, Dataset: $dataset"
    echo "Batch size: $model_batch_size"
    echo "Extra args: $extra_args"
    echo "Working directory: $(pwd)"
    
    # 检查必要的文件和目录
    if [ ! -f "$PROJECT_ROOT/src/generation/model_inference.py" ]; then
        echo "Error: model_inference.py not found in $PROJECT_ROOT/src/generation/"
        return 1
    fi
    
    # 检查数据目录 - 使用绝对路径
    if [ ! -d "$PROJECT_ROOT/$data_dir" ]; then
        echo "Error: Data directory $PROJECT_ROOT/$data_dir not found"
        return 1
    fi
    
    # 构建命令 - 使用绝对路径
    cmd="cd '$PROJECT_ROOT/src/generation' && python model_inference.py \
        --model $model \
        --dataset $dataset \
        --n_samples $N_SAMPLES \
        --batch_size $model_batch_size \
        --cache_dir '$CACHE_DIR' \
        --data_dir '../../$data_dir' \
        --output_dir '../../$results_dir' \
        --exp_name $exp_name \
        $extra_args"
    
    # 运行命令并保存日志
    log_file="$log_dir/${exp_name}.log"
    # 确保日志目录存在
    mkdir -p "$log_dir"
    # 创建日志文件并写入命令（只有在实验需要运行时才写入）
    echo "Command: $cmd" > "$log_file"
    echo "Started at: $(date)" >> "$log_file"
    echo "Project root: $PROJECT_ROOT" >> "$log_file"
    echo "Working directory: $(pwd)" >> "$log_file"
    echo "----------------------------------------" >> "$log_file"
    
    # 执行命令并捕获退出状态 - 强化错误捕获
    echo "$(date): Starting actual execution of: $exp_name" | tee -a "$ERROR_LOG_FILE"
    echo "$(date): Command: $cmd" | tee -a "$ERROR_LOG_FILE"
    
    # 使用timeout防止无限挂起，并捕获所有输出
    timeout 7200 bash -c "$cmd" >> "$log_file" 2>&1
    exit_status=$?
    
    echo "$(date): Command finished with exit status: $exit_status" | tee -a "$ERROR_LOG_FILE"
    
    # 详细记录退出状态含义
    case $exit_status in
        0)
            echo "$(date): SUCCESS - Exit status 0: Command completed successfully" | tee -a "$ERROR_LOG_FILE"
            ;;
        124)
            echo "$(date): TIMEOUT - Exit status 124: Command timed out after 2 hours" | tee -a "$ERROR_LOG_FILE"
            ;;
        125)
            echo "$(date): TIMEOUT_SIGNAL - Exit status 125: Timeout kill signal" | tee -a "$ERROR_LOG_FILE"
            ;;
        126)
            echo "$(date): NOT_EXECUTABLE - Exit status 126: Command found but not executable" | tee -a "$ERROR_LOG_FILE"
            ;;
        127)
            echo "$(date): NOT_FOUND - Exit status 127: Command not found" | tee -a "$ERROR_LOG_FILE"
            ;;
        128)
            echo "$(date): INVALID_EXIT - Exit status 128: Invalid exit argument" | tee -a "$ERROR_LOG_FILE"
            ;;
        130)
            echo "$(date): CTRL_C - Exit status 130: Script terminated by Ctrl+C (SIGINT)" | tee -a "$ERROR_LOG_FILE"
            ;;
        137)
            echo "$(date): SIGKILL - Exit status 137: Process killed by SIGKILL" | tee -a "$ERROR_LOG_FILE"
            ;;
        143)
            echo "$(date): SIGTERM - Exit status 143: Process terminated by SIGTERM" | tee -a "$ERROR_LOG_FILE"
            ;;
        *)
            echo "$(date): ERROR - Exit status $exit_status: Unexpected error occurred" | tee -a "$ERROR_LOG_FILE"
            ;;
    esac
    
    echo "----------------------------------------" >> "$log_file"
    echo "Finished at: $(date)" >> "$log_file"
    echo "Exit status: $exit_status" >> "$log_file"
    
    if [ $exit_status -eq 0 ]; then
        echo "$(date): Experiment $exp_name completed successfully"
        echo "SUCCESS: Experiment completed successfully" >> "$log_file"
        SUCCESSFUL_EXPERIMENTS=$((SUCCESSFUL_EXPERIMENTS + 1))
        echo "$(date): SUCCESS: $exp_name - Total successful: $SUCCESSFUL_EXPERIMENTS" | tee -a "$ERROR_LOG_FILE"
    else
        echo "$(date): Experiment $exp_name FAILED with exit code $exit_status"
        echo "ERROR: Experiment failed with exit code $exit_status" >> "$log_file"
        echo "Check log file for details: $log_file"
        
        # 记录到全局错误追踪
        GLOBAL_ERROR_COUNT=$((GLOBAL_ERROR_COUNT + 1))
        FAILED_EXPERIMENTS+=("$exp_name")
        
        # 记录到全局错误日志 - 包含详细错误信息
        echo "$(date): FAILED - $exp_name (exit code: $exit_status)" >> "$ERROR_LOG_FILE"
        echo "Log file: $log_file" >> "$ERROR_LOG_FILE"
        
        # 提取日志文件中的错误信息
        if [ -f "$log_file" ]; then
            echo "=== ERROR ANALYSIS ===" >> "$ERROR_LOG_FILE"
            
            # 查找Python错误和异常
            if grep -i -E "(error|exception|traceback|failed|fatal)" "$log_file" >/dev/null 2>&1; then
                echo "Python errors found:" >> "$ERROR_LOG_FILE"
                grep -i -E "(error|exception|traceback|failed|fatal)" "$log_file" | tail -10 >> "$ERROR_LOG_FILE"
            else
                echo "No obvious Python errors found" >> "$ERROR_LOG_FILE"
            fi
            
            # 查找CUDA相关错误
            if grep -i "cuda\|gpu\|memory" "$log_file" >/dev/null 2>&1; then
                echo "CUDA/GPU related messages:" >> "$ERROR_LOG_FILE"
                grep -i "cuda\|gpu\|memory" "$log_file" | tail -5 >> "$ERROR_LOG_FILE"
            fi
            
            # 查找进程被杀死的信息
            if grep -i "killed\|terminated\|sigkill\|sigterm" "$log_file" >/dev/null 2>&1; then
                echo "Process termination messages:" >> "$ERROR_LOG_FILE"
                grep -i "killed\|terminated\|sigkill\|sigterm" "$log_file" >> "$ERROR_LOG_FILE"
            fi
            
            # 最后20行用于上下文
            echo "Last 20 lines of log:" >> "$ERROR_LOG_FILE"
            echo "----" >> "$ERROR_LOG_FILE"
            tail -20 "$log_file" >> "$ERROR_LOG_FILE"
            echo "----" >> "$ERROR_LOG_FILE"
            
            echo "=== END ERROR ANALYSIS ===" >> "$ERROR_LOG_FILE"
        else
            echo "ERROR: Log file $log_file not found!" >> "$ERROR_LOG_FILE"
        fi
        echo "" >> "$ERROR_LOG_FILE"
        
        # 如果错误太多，停止实验
        if [ $GLOBAL_ERROR_COUNT -ge 3 ]; then
            echo "$(date): ERROR: Too many experiments failed ($GLOBAL_ERROR_COUNT failures). Stopping batch execution."
            echo "$(date): ERROR: Stopping due to $GLOBAL_ERROR_COUNT failures" >> "$ERROR_LOG_FILE"
            echo "Failed experiments: ${FAILED_EXPERIMENTS[*]}" >> "$ERROR_LOG_FILE"
            echo "Detailed error information saved to: $ERROR_LOG_FILE" >> "$ERROR_LOG_FILE"
            echo ""
            echo "========== DEBUGGING HELP =========="
            echo "1. Check detailed errors in: $ERROR_LOG_FILE"
            echo "2. Check individual experiment logs in: $log_dir/"
            echo "3. Common issues to check:"
            echo "   - GPU memory (nvidia-smi)"
            echo "   - Disk space (df -h)"
            echo "   - Model cache directory permissions: $CACHE_DIR"
            echo "   - Data directory exists: $PROJECT_ROOT/$data_dir"
            echo "4. To resume from last successful experiment, run with --skip-completed flag"
            echo "===================================="
            echo ""
            echo "Check error log: $ERROR_LOG_FILE"
            exit 1
        else
            echo "继续运行下一个实验... 错误计数: $GLOBAL_ERROR_COUNT/3"
            echo "建议在继续前检查错误日志: $ERROR_LOG_FILE"
        fi
    fi
}

# 1. Baseline实验（温度0.8, repetition_penalty=1, do_sample=true）
echo "$(date): Running baseline experiments..."
BASELINE_COUNT=0
for model in "${MODELS[@]}"; do
    echo "$(date): Starting baseline experiments for model: $model" | tee -a "$ERROR_LOG_FILE"
    for dataset in "${DATASETS[@]}"; do
        BASELINE_COUNT=$((BASELINE_COUNT + 1))
        exp_name="${model}_${dataset}_baseline"
        echo "$(date): [Baseline $BASELINE_COUNT/12] About to run: $exp_name" | tee -a "$ERROR_LOG_FILE"
        
        # 检查是否已完成
        if [ -f "$results_dir/${exp_name}.json" ]; then
            echo "$(date): [Baseline $BASELINE_COUNT/12] Skipping completed: $exp_name" | tee -a "$ERROR_LOG_FILE"
            SUCCESSFUL_EXPERIMENTS=$((SUCCESSFUL_EXPERIMENTS + 1))
            continue
        fi
        
        echo "$(date): [Baseline $BASELINE_COUNT/12] Executing: $exp_name" | tee -a "$ERROR_LOG_FILE"
        
        # 记录执行前的系统状态
        echo "$(date): Pre-execution system status:" | tee -a "$ERROR_LOG_FILE"
        echo "  GPU Memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1)" | tee -a "$ERROR_LOG_FILE"
        echo "  Disk Space: $(df -h / | tail -1 | awk '{print $4 " available"}')" | tee -a "$ERROR_LOG_FILE"
        echo "  RAM Used: $(free -h | grep Mem | awk '{print $3 "/" $2}')" | tee -a "$ERROR_LOG_FILE"
        
        # 执行实验并监控进程状态
        if run_experiment $model $dataset $exp_name "--do_sample --temperature 0.8 --repetition_penalty 1.0"; then
            echo "$(date): [Baseline $BASELINE_COUNT/12] ✅ SUCCESS: $exp_name" | tee -a "$ERROR_LOG_FILE"
        else
            local run_exit_code=$?
            echo "$(date): [Baseline $BASELINE_COUNT/12] ❌ FAILED: $exp_name (function exit: $run_exit_code)" | tee -a "$ERROR_LOG_FILE"
            
            # 记录失败后的系统状态
            echo "$(date): Post-failure system status:" | tee -a "$ERROR_LOG_FILE"
            echo "  GPU Memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1)" | tee -a "$ERROR_LOG_FILE"
            echo "  Disk Space: $(df -h / | tail -1 | awk '{print $4 " available"}')" | tee -a "$ERROR_LOG_FILE"
            echo "  RAM Used: $(free -h | grep Mem | awk '{print $3 "/" $2}')" | tee -a "$ERROR_LOG_FILE"
            
            # 如果失败了，记录详细信息但继续下一个实验
            echo "$(date): Continuing with next experiment despite failure..." | tee -a "$ERROR_LOG_FILE"
        fi
        
        echo "$(date): [Baseline $BASELINE_COUNT/12] Finished: $exp_name" | tee -a "$ERROR_LOG_FILE"
    done
    echo "$(date): Completed baseline experiments for model: $model" | tee -a "$ERROR_LOG_FILE"
done
echo "$(date): All baseline experiments completed" | tee -a "$ERROR_LOG_FILE"

# 2. 温度实验（0.4, 1.0, 1.2, 1.6）
echo "$(date): Running temperature experiments..."
TEMPERATURES=(0.4 1.0 1.2 1.6)  # 0.8已经在baseline中
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for temp in "${TEMPERATURES[@]}"; do
            exp_name="${model}_${dataset}_temp${temp}"
            run_experiment $model $dataset $exp_name "--do_sample --temperature $temp --repetition_penalty 1.0"
        done
    done
done

# 3. Repetition Penalty实验（0.4, 0.8, 1.2, 1.6）
echo "$(date): Running repetition penalty experiments..."
REP_PENALTIES=(0.4 0.8 1.2 1.6)  # 1.0已经在baseline中
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for rep in "${REP_PENALTIES[@]}"; do
            exp_name="${model}_${dataset}_rep${rep}"
            run_experiment $model $dataset $exp_name "--do_sample --temperature 0.8 --repetition_penalty $rep"
        done
    done
done

# 4. Beam Search实验（num_beams: 3, 5, 7）
echo "$(date): Running beam search experiments..."
BEAM_SIZES=(3 5 7)  # 1已经在baseline中
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for beams in "${BEAM_SIZES[@]}"; do
            exp_name="${model}_${dataset}_beam${beams}"
            # Beam search不使用sampling
            run_experiment $model $dataset $exp_name "--num_beams $beams --repetition_penalty 1.0"
        done
    done
done

# 5. 纯贪心解码（do_sample=false）
echo "$(date): Running greedy decoding experiments..."
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        exp_name="${model}_${dataset}_greedy"
        run_experiment $model $dataset $exp_name "--repetition_penalty 1.0"
    done
done

# 6. Top-p实验（0.7）
echo "$(date): Running top-p experiments..."
TOP_P_VALUES=(0.7)  # 只做0.7，0.96和0.9不做
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for topp in "${TOP_P_VALUES[@]}"; do
            exp_name="${model}_${dataset}_topp${topp}"
            run_experiment $model $dataset $exp_name "--do_sample --top_p $topp --temperature 0.8 --repetition_penalty 1.0"
        done
    done
done

# 7. Top-k实验（20）
echo "$(date): Running top-k experiments..."
TOP_K_VALUES=(20)  # 只做20，40和30不做
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for topk in "${TOP_K_VALUES[@]}"; do
            exp_name="${model}_${dataset}_topk${topk}"
            run_experiment $model $dataset $exp_name "--do_sample --top_k $topk --temperature 0.8 --repetition_penalty 1.0"
        done
    done
done

# 实验完成统计
echo "$(date): All experiment loops completed!"
echo "========================================"
echo "实验统计:"
echo "总实验数: $TOTAL_EXPERIMENTS"
echo "成功实验数: $SUCCESSFUL_EXPERIMENTS"
echo "失败实验数: ${#FAILED_EXPERIMENTS[@]}"

if [ ${#FAILED_EXPERIMENTS[@]} -gt 0 ]; then
    echo ""
    echo "失败的实验列表:"
    for failed_exp in "${FAILED_EXPERIMENTS[@]}"; do
        echo "  - $failed_exp"
    done
    echo ""
    echo "详细错误信息请查看: $log_dir/failed_experiments.log"
    echo ""
    echo "$(date): 由于有实验失败，跳过summary生成"
    echo "请检查失败的实验并修复问题后重新运行"
    exit 1
else
    echo ""
    echo "$(date): 所有实验都成功完成！"
    
    # 生成实验汇总报告
    echo "$(date): Generating summary report..."
    # 确保在正确的目录下运行
    cd "$PROJECT_ROOT" || {
        echo "Error: Cannot change to project root directory for summary generation"
        exit 1
    }

    # 检查摘要脚本是否存在
    if [ ! -f "src/evaluation/generate_summary.py" ]; then
        echo "$(date): Warning: generate_summary.py not found, skipping summary report generation"
    else
        python src/evaluation/generate_summary.py --results_dir $results_dir --output_file $results_dir/summary.json
        if [ $? -eq 0 ]; then
            echo "$(date): Summary report generated successfully"
        else
            echo "$(date): Warning: Failed to generate summary report"
        fi
    fi

    echo "$(date): Experiment batch completed successfully!"
fi