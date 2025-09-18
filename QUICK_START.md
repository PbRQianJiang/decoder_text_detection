# 快速开始指南

## 1. 环境准备

```bash
# 安装依赖包
pip install -r requirements.txt

# 测试环境是否正确配置
python test_setup.py
```

## 2. 第一阶段：生成文本数据

### 生成所有数据集的prompts
```bash
python src/generation/data_loader.py
```

### 运行单个实验（推荐先测试）
```bash
# 使用Falcon-7B在XSum数据集上进行baseline实验
bash scripts/run_single.sh falcon-7b xsum --baseline

# 测试不同的解码策略
bash scripts/run_single.sh falcon-7b xsum --temp 1.2  # 温度=1.2
bash scripts/run_single.sh falcon-7b xsum --beam 5     # Beam search with 5 beams
bash scripts/run_single.sh falcon-7b xsum --greedy    # 贪心解码
```

### 批量运行所有实验
```bash
# 这会运行所有模型、数据集和参数组合（耗时较长）
bash scripts/run_experiments.sh
```

## 3. 第二阶段：检测评估（待实现）

```bash
# 运行Fast-DetectGPT检测
python src/detection/run_detection.py \
    --input_dir results/ \
    --output_dir experiments/detection_results/

# 分析检测结果
python src/evaluation/analyze_detection.py \
    --detection_dir experiments/detection_results/ \
    --output_file experiments/analysis/detection_analysis.json
```

## 4. 第三阶段：算法改进（待实现）

```bash
# 训练改进的检测器
python src/improved_detection/train_improved.py \
    --train_data experiments/generation_results/ \
    --model_save_path models/improved_detector/

# 评估改进效果
python src/improved_detection/evaluate.py \
    --model_path models/improved_detector/ \
    --test_data experiments/generation_results/test/
```

## 5. 查看结果

### 生成汇总报告
```bash
python src/evaluation/generate_summary.py \
    --results_dir results/ \
    --output_file results/summary.json
```

### 查看结果文件
```bash
# 查看生成的文本样本
cat results/falcon-7b_xsum_baseline.json | python -m json.tool | less

# 查看汇总统计
cat results/summary.csv
```

## 常见问题

### Q: GPU内存不足怎么办？
A: 可以尝试：
1. 减少批处理大小
2. 使用更小的模型（如Falcon-7B）
3. 使用量化技术（bitsandbytes）

### Q: 如何只测试特定的参数组合？
A: 使用`run_single.sh`脚本，具体参数见脚本帮助

### Q: 如何添加新的模型？
A: 在`config/models_config.yaml`中添加模型配置

### Q: 如何修改生成参数？
A: 编辑`config/generation_config.yaml`文件

## 实验命名规则

生成的结果文件命名格式：
- `{model}_{dataset}_baseline.json` - 基线配置
- `{model}_{dataset}_temp{value}.json` - 温度实验
- `{model}_{dataset}_beam{value}.json` - Beam search
- `{model}_{dataset}_greedy.json` - 贪心解码
- `{model}_{dataset}_topp{value}.json` - Top-p采样
- `{model}_{dataset}_topk{value}.json` - Top-k采样
- `{model}_{dataset}_rep{value}.json` - 重复惩罚

## 下一步计划

1. 完成Fast-DetectGPT的完整实现
2. 添加更多检测基线（GPTZero, DetectGPT等）
3. 实现检测结果的可视化
4. 开发改进的检测算法
5. 进行大规模实验验证
