# 项目结构说明文档

## 项目概述
本项目旨在研究不同解码策略对AI生成文本检测器的影响，并改进Fast-DetectGPT算法以提高其在不同解码策略下的鲁棒性。

## 目录结构

```
decoder_text_detection/
│
├── src/                           # 源代码主目录
│   ├── generation/                # 文本生成模块
│   │   ├── __init__.py
│   │   ├── data_loader.py        # 数据加载和预处理
│   │   └── model_inference.py    # 模型推理和文本生成
│   │
│   ├── detection/                 # AI文本检测模块
│   │   ├── __init__.py
│   │   └── fast_detect_gpt.py    # Fast-DetectGPT实现
│   │
│   ├── improved_detection/        # 改进的检测算法模块
│   │   └── __init__.py           # 将包含改进版本的检测器
│   │
│   └── evaluation/                # 评估和分析模块
│       ├── __init__.py
│       └── generate_summary.py   # 结果汇总和分析
│
├── config/                        # 配置文件目录
│   ├── models_config.yaml        # 模型配置
│   ├── generation_config.yaml    # 生成参数配置
│   └── datasets_config.yaml      # 数据集配置
│
├── scripts/                       # 执行脚本目录
│   ├── run_single.sh             # 单个实验运行脚本
│   └── run_experiments.sh        # 批量实验脚本
│
├── experiments/                   # 实验结果目录
│   ├── generation_results/        # 生成文本结果
│   ├── detection_results/         # 检测结果
│   └── analysis/                  # 分析结果
│
├── baseline/                      # 基线方法目录
│   └── fast-detect-gpt/          # 原始Fast-DetectGPT代码（已存在）
│                                  # 未来将git clone其他检测器到此目录
│
├── data/                         # 数据目录
│   └── prompts/                  # 预处理的提示词
│
├── results/                      # 最终结果目录
├── outputs/                      # 输出文件目录
├── logs/                         # 日志文件目录
│
├── requirements.txt              # Python依赖包
├── README.md                     # 项目说明文档
├── PROJECT_STRUCTURE.md          # 本文档
└── test_setup.py                 # 环境测试脚本
```

## 各模块功能说明

### 1. src/generation/ - 文本生成模块
**功能**: 使用不同的LLM模型和解码策略生成文本

- `data_loader.py`: 
  - 加载和预处理数据集（XSum, SQuAD, WritingPrompts, WMT16）
  - 生成提示词（prompts）
  - 数据采样和格式化

- `model_inference.py`:
  - 加载预训练模型（LLaMA-3, Mixtral, Falcon, Qwen）
  - 实现多种解码策略：
    - 贪心解码
    - 温度采样
    - Top-k/Top-p采样
    - Beam Search
    - 重复惩罚
  - 批量生成文本

### 2. src/detection/ - AI文本检测模块
**功能**: 实现AI文本检测算法的统一接口

- `fast_detect_gpt.py`: Fast-DetectGPT算法的本地实现（占位）
- 主要使用baseline目录下的原始实现

### 3. src/improved_detection/ - 改进检测模块
**功能**: 开发对不同解码策略鲁棒的检测方法

- 将包含改进版本的Fast-DetectGPT
- 考虑解码策略特征的检测算法

### 4. src/evaluation/ - 评估分析模块
**功能**: 评估检测性能和分析结果

- `generate_summary.py`:
  - 汇总实验结果
  - 计算性能指标（准确率、F1分数等）
  - 生成可视化报告
  - 分析解码策略对检测的影响

### 5. config/ - 配置文件
**功能**: 集中管理所有配置参数

- `models_config.yaml`: 模型路径和加载配置
- `generation_config.yaml`: 各种解码策略的参数
- `datasets_config.yaml`: 数据集信息和提示词模板

### 6. scripts/ - 执行脚本
**功能**: 自动化实验流程

- `run_single.sh`: 运行单个实验
- `run_experiments.sh`: 批量运行所有实验组合

### 7. experiments/ - 实验结果
**功能**: 存储和组织实验数据

- `generation_results/`: 不同参数下生成的文本
- `detection_results/`: 检测算法的输出结果
- `analysis/`: 统计分析和可视化结果

## 工作流程

### 第一阶段：文本生成
1. 加载数据集，提取前缀
2. 使用不同模型和解码策略生成文本
3. 保存生成结果（人类文本 vs AI文本）

### 第二阶段：检测评估
1. 对生成的文本运行Fast-DetectGPT
2. 记录检测结果和置信度
3. 分析不同解码策略对检测的影响

### 第三阶段：算法改进
1. 分析检测失败的案例
2. 识别解码策略的特征模式
3. 开发改进的检测算法
4. 验证改进效果

## 实验参数矩阵

### 模型
- LLaMA-3 7B Instruct
- Mixtral 8x7B Instruct
- Falcon 7B Instruct
- Qwen 2.5 7B Instruct

### 数据集
- XSum（新闻）
- SQuAD（问答）
- WritingPrompts（创意写作）
- WMT16（英语/德语）

### 解码参数
- **温度**: 0.4, 0.8, 1.0, 1.2, 1.6
- **重复惩罚**: 0.4, 0.8, 1.0, 1.2, 1.6
- **Beam Size**: 1, 3, 5, 7
- **Top-p**: 0.7
- **Top-k**: 20
- **贪心解码**: do_sample=False

## 使用说明

### 1. 环境准备
```bash
# 安装依赖
pip install -r requirements.txt

# 测试环境
python test_setup.py
```

### 2. 运行实验
```bash
# 生成文本
bash scripts/run_experiments.sh

# 或运行单个实验
bash scripts/run_single.sh llama3-7b xsum --baseline
```

### 3. 检测评估
```bash
# 运行检测（待实现）
python src/detection/run_detection.py --input results/

# 分析结果
python src/evaluation/generate_summary.py
```

### 4. 算法改进
```bash
# 训练改进模型（待实现）
python src/improved_detection/train.py

# 评估改进效果
python src/improved_detection/evaluate.py
```

## 预期成果

1. **数据集**: 不同解码策略下的AI生成文本数据集
2. **分析报告**: 解码策略对检测性能的影响分析
3. **改进算法**: 对解码策略鲁棒的检测方法
4. **论文**: 研究发现和方法创新的学术论文

## 注意事项

- 模型缓存路径: `/mnt/data/users/qian_jiang/models`
- 每个实验生成500个样本对（人类+AI）
- 实验遵循单一变量原则
- 所有结果以JSON格式保存，便于后续分析

## 后续计划

1. 完善Fast-DetectGPT的核心算法实现
2. 添加更多检测基线方法（GPTZero, DetectGPT等）
3. 开发可视化分析工具
4. 实现改进的检测算法
5. 进行大规模实验验证
