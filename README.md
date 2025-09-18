# AI文本检测鲁棒性研究：解码策略的影响与改进

本项目研究不同解码策略对AI生成文本检测器的影响，并改进Fast-DetectGPT算法以提高其鲁棒性。

## 项目目标

1. **分析影响**: 系统性研究不同解码策略（温度、Top-k/p、Beam Search等）对AI文本检测器性能的影响
2. **算法改进**: 基于分析结果，改进Fast-DetectGPT算法，使其对不同解码策略更加鲁棒
3. **数据集构建**: 创建包含多种解码策略的AI生成文本数据集，用于检测器的训练和评估

## 项目结构

详细的项目结构说明请参见 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)

主要模块：
- **src/generation/**: 文本生成模块（多模型、多解码策略）
- **src/detection/**: AI文本检测模块（Fast-DetectGPT等）
- **src/improved_detection/**: 改进的检测算法
- **src/evaluation/**: 评估和分析工具
- **config/**: 配置文件（模型、数据集、参数）
- **scripts/**: 自动化脚本
- **experiments/**: 实验结果存储

## 支持的模型

- **llama3-7b**: Meta-Llama-3-8B-Instruct
- **mixtral-8x7b**: Mixtral-8x7B-Instruct-v0.1
- **falcon-7b**: falcon-7b-instruct
- **qwen3-8b**: Qwen2.5-7B-Instruct

模型缓存路径：`/mnt/data/users/qian_jiang/models`

## 支持的数据集

- **xsum**: 新闻摘要数据集
- **squad**: 问答数据集
- **writing**: 写作提示数据集
- **wmt16_en**: WMT16英语翻译数据集
- **wmt16_de**: WMT16德语翻译数据集

## 测试的解码参数

### Baseline配置
- temperature: 0.8
- repetition_penalty: 1.0
- do_sample: True

### 变量测试（单一变量原则）

1. **温度 (Temperature)**
   - 测试值：0.4, 0.8, 1.0, 1.2, 1.6
   - 保持其他参数为baseline值

2. **重复惩罚 (Repetition Penalty)**
   - 测试值：0.4, 0.8, 1.0, 1.2, 1.6
   - 保持其他参数为baseline值

3. **Beam Search**
   - beam数量：1, 3, 5, 7
   - 注意：beam search时do_sample=False

4. **贪心解码**
   - do_sample: False
   - 不使用任何采样策略

5. **Top-p采样**
   - 测试值：0.7 (0.96和0.9跳过)
   - 保持temperature=0.8

6. **Top-k采样**
   - 测试值：20 (40和30跳过)
   - 保持temperature=0.8

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 生成数据集prompts

```bash
python data_loader.py
```

### 3. 运行单个实验

```bash
# 运行baseline实验
bash run_single.sh llama3-7b xsum --baseline

# 运行温度实验
bash run_single.sh llama3-7b xsum --temp 1.2

# 运行beam search
bash run_single.sh llama3-7b xsum --beam 5

# 运行贪心解码
bash run_single.sh llama3-7b xsum --greedy

# 运行top-p采样
bash run_single.sh llama3-7b xsum --topp 0.7

# 运行top-k采样
bash run_single.sh llama3-7b xsum --topk 20
```

### 4. 批量运行所有实验

```bash
# 运行所有模型、数据集和参数组合
bash run_experiments.sh
```

### 5. 生成汇总报告

```bash
python generate_summary.py --results_dir results --output_file results/summary.json
```

## 输出格式

每个实验生成一个JSON文件，包含：
- 模型名称
- 数据集名称
- 生成配置参数
- 样本数量
- 结果列表，每个结果包含：
  - dataset: 数据集名称
  - prefix: 使用的前缀
  - human_text: 人类文本
  - ai_generated: AI生成的文本
  - generation_config: 生成配置
  - model: 模型名称

## 实验命名规则

实验文件命名格式：`{model}_{dataset}_{config}.json`

例如：
- `llama3-7b_xsum_baseline.json` - baseline配置
- `llama3-7b_xsum_temp1.2.json` - 温度1.2
- `llama3-7b_xsum_beam5.json` - beam search with 5 beams
- `llama3-7b_xsum_greedy.json` - 贪心解码
- `llama3-7b_xsum_topp0.7.json` - top-p=0.7
- `llama3-7b_xsum_topk20.json` - top-k=20

## 注意事项

1. 确保有足够的GPU内存来加载模型
2. 首次运行会下载模型，需要较长时间
3. 每个模型对每个数据集生成500个样本（人类文本和AI文本各500个）
4. 生成的文本长度会与人类文本保持基本一致

## 提示词模板

### XSum (新闻)
- System: "You are a News writer."
- User: "Please write an article with about 150 words starting exactly with: {prefix}"

### WritingPrompts (小说)
- System: "You are a Fiction writer."
- User: "Please write an article with about 150 words starting exactly with: {prefix}"

### SQuAD (技术文档)
- System: "You are a Technical writer."
- User: "Please write an article with about 150 words starting exactly with: {prefix}"

### WMT16 (翻译)
- System: "You are an English/German writer."
- User: "Please write an article with about 150 words starting exactly with: {prefix}"
