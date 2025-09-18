# 推理修复说明

## 问题发现

通过对比 fast-detect-gpt 的实现，发现我们之前的推理方式存在根本性问题：

### 问题根源
1. **错误的输入方式**：使用了 chat template 引入了 system/user/assistant 格式
2. **不正确的解码**：尝试用字符串替换去掉输入部分，导致系统提示词泄露

### fast-detect-gpt 的正确方式
```python
# 直接使用prefix作为输入
input_text = prompt['prefix']

# 简单解码，不需要后处理
generated_text = tokenizer.decode(output, skip_special_tokens=True)
```

## 修复方案

### 核心修改
1. **简化输入构建**：直接使用 prefix，不使用 chat template
2. **简化解码过程**：直接解码输出，不需要复杂的后处理
3. **移除后处理**：从根本上解决问题，而不是事后修补

### 修改前后对比

**修改前（有问题的方式）**：
```python
# 构建chat格式输入
messages = [
    {"role": "system", "content": "You are a Technical writer."},
    {"role": "user", "content": f"Please write... {prefix}"}
]
input_text = tokenizer.apply_chat_template(messages, ...)

# 复杂的后处理清理
generated_text = postprocessor.clean_system_prompts(generated_text)
```

**修改后（正确的方式）**：
```python
# 直接使用prefix
input_text = prompt['prefix']

# 简单解码
generated_text = tokenizer.decode(output, skip_special_tokens=True)
```

### 结果验证

测试结果显示修复成功：
- ✅ 没有系统提示词泄露
- ✅ 没有 [INST]/[/INST] 标记
- ✅ 没有 <think> 思考过程
- ✅ 生成文本自然延续 prefix

## 文件结构

```
src/generation/
├── model_inference.py           # 修复后的推理类
├── data_loader.py              # 数据加载器
└── README_inference_fix.md     # 本说明文档
```

## 使用方式

现在可以直接使用修复后的推理，与 fast-detect-gpt 完全兼容：

```bash
python model_inference.py \
    --model llama3-7b \
    --dataset squad \
    --exp_name my_experiment \
    --do_sample \
    --temperature 0.8
```

## 输出格式

生成的结果文件结构简化为：
```json
{
  "dataset": "squad",
  "prefix": "prompt前缀...",
  "human_text": "人类原始文本...",
  "ai_generated": "AI生成文本（从prefix开始）...",
  "generation_config": {...},
  "model": "llama3-7b"
}
```

## 关键优势

1. **与 fast-detect-gpt 完全兼容**：使用相同的生成和解码方式
2. **根本性解决问题**：不需要事后修补，从源头避免异常
3. **简化流程**：减少了复杂的后处理逻辑
4. **提高效率**：减少了不必要的计算开销
