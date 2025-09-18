"""
模型推理脚本
支持多种LLM模型和解码策略
"""

import os
import json
import torch
import argparse
import random
import numpy as np
from typing import List, Dict, Any
from tqdm import tqdm
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from data_loader import DataLoader

# 设置HuggingFace token
os.environ["HUGGINGFACE_HUB_TOKEN"] = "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"
os.environ["HF_TOKEN"] = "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"


class ModelInference:
    """模型推理类，支持多种解码策略"""
    
    def __init__(self, model_name: str, cache_dir: str = "/mnt/data/users/qian_jiang/models", device: str = "cuda"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # 模型名称映射（优先使用instruct版本）
        self.model_mapping = {
            'llama3-7b': 'meta-llama/Meta-Llama-3-8B-Instruct',  # 使用Instruct版本
            'mixtral-8x7b': 'mistralai/Mixtral-8x7B-Instruct-v0.1',  # 使用Instruct版本
            'qwen3-8b': 'Qwen/Qwen2.5-8B-Instruct'  # 修正为Qwen2.5-8B-Instruct
        }
        
        # 加载模型和tokenizer
        self.load_model()
    
    def load_model(self):
        """加载模型和tokenizer"""
        print(f"Loading model: {self.model_name}")
        
        # 获取实际的模型路径
        if self.model_name in self.model_mapping:
            model_path = self.model_mapping[self.model_name]
        else:
            model_path = self.model_name
        
        # 首先尝试从本地缓存加载
        local_model_path = os.path.join(self.cache_dir, model_path.replace('/', '_'))
        
        # HuggingFace token
        hf_token = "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"
        
        try:
            if os.path.exists(local_model_path):
                print(f"Loading from local cache: {local_model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    local_model_path,
                    token=hf_token
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    local_model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                    token=hf_token
                )
            else:
                print(f"Loading from HuggingFace: {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    cache_dir=self.cache_dir,
                    trust_remote_code=True,
                    token=hf_token
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    cache_dir=self.cache_dir,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                    token=hf_token
                )
        except Exception as e:
            print(f"Error loading model {model_path}: {e}")
            print("Trying alternative loading method...")
            # 备用加载方法
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, 
                trust_remote_code=True,
                token=hf_token
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                token=hf_token
            ).to(self.device)
        
        # 设置pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 对于decoder-only模型，设置left-padding以获得正确的生成结果
        self.tokenizer.padding_side = 'left'
        
        self.model.eval()
        print(f"Model loaded successfully on {self.device}")
    
    def generate_text(self, prompt: Dict[str, Any], generation_config: Dict[str, Any]) -> str:
        """生成单个文本"""
        return self.generate_batch([prompt], generation_config)[0]
    
    def generate_batch(self, prompts: List[Dict[str, Any]], generation_config: Dict[str, Any]) -> List[str]:
        """批量生成文本，提高显存利用率和推理速度"""
        input_texts = []
        
        # 构建所有输入文本 - 直接使用prefix，与fast-detect-gpt保持一致
        for prompt in prompts:
            # 直接使用prefix作为输入，不使用chat模板
            input_text = prompt['prefix']
            input_texts.append(input_text)
        
        # 批量tokenize输入
        inputs = self.tokenizer(
            input_texts, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512, 
            padding=True  # 重要：批处理需要padding
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # 设置生成参数（使用第一个prompt的expected_length作为默认值）
        gen_config = {
            'max_new_tokens': prompts[0].get('expected_length', 150),
            'min_length': 50,
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
            **generation_config
        }
        
        # 批量生成文本
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_config)
        
        # 解码所有输出 - 与fast-detect-gpt保持一致的方式
        generated_texts = []
        for i, output in enumerate(outputs):
            # 使用skip_special_tokens=True，与fast-detect-gpt一致
            generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
            
            # 检查生成的文本是否只是重复了输入
            input_text = input_texts[i]
            if generated_text.strip() == input_text.strip():
                # 如果完全重复，尝试强制生成更多内容
                print(f"Warning: Generated text identical to input for sample {i}. Input length: {len(input_text.split())} words")
                # 添加简单的后处理：如果生成文本与输入相同，添加省略号表示继续
                generated_text = generated_text + "..."
            
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def process_dataset(self, dataset_data: List[Dict[str, Any]], generation_config: Dict[str, Any], 
                       output_file: str = None, save_interval: int = 100, batch_size: int = 8) -> List[Dict[str, Any]]:
        """处理整个数据集，支持批处理和增量保存"""
        results = []
        
        # 如果输出文件存在，先加载已有结果
        if output_file and os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                    if 'results' in existing_data:
                        results = existing_data['results']
                        print(f"Loaded {len(results)} existing results from {output_file}")
            except Exception as e:
                print(f"Warning: Could not load existing results: {e}")
        
        start_idx = len(results)
        total_samples = len(dataset_data)
        remaining_data = dataset_data[start_idx:]
        
        print(f"Using batch size: {batch_size}")
        
        # 批处理
        for i in tqdm(range(0, len(remaining_data), batch_size), 
                     desc="Generating texts (batches)", 
                     total=(len(remaining_data) + batch_size - 1) // batch_size):
            
            batch_prompts = remaining_data[i:i + batch_size]
            
            try:
                # 批量生成AI文本
                ai_generated_texts = self.generate_batch(batch_prompts, generation_config)
                
                # 处理批次中的每个结果
                for j, (prompt, ai_generated) in enumerate(zip(batch_prompts, ai_generated_texts)):
                    # 获取人类文本（原始文本）
                    human_text = prompt['full_text']
                    
                    # 截断到相似长度，与fast-detect-gpt保持一致
                    ai_words = ai_generated.split()
                    human_words = human_text.split()
                    target_length = min(len(ai_words), len(human_words))
                    
                    ai_generated = ' '.join(ai_words[:target_length])
                    human_text = ' '.join(human_words[:target_length])
                    
                    # 保存结果 - 简化结构，与fast-detect-gpt保持一致
                    result = {
                        'dataset': prompt['dataset'],
                        'prefix': prompt['prefix'],
                        'human_text': human_text,
                        'ai_generated': ai_generated,
                        'generation_config': generation_config,
                        'model': self.model_name
                    }
                    results.append(result)
                
                # 增量保存
                if output_file and len(results) % save_interval == 0:
                    self._save_incremental_results(results, generation_config, output_file)
                    print(f"Incremental save: {len(results)} samples saved to {output_file}")
                
            except Exception as e:
                print(f"Error processing batch starting at index {i}: {e}")
                # 如果批处理失败，尝试单个处理
                print("Falling back to single-sample processing for this batch...")
                for prompt in batch_prompts:
                    try:
                        ai_generated = self.generate_text(prompt, generation_config)
                        human_text = prompt['full_text']
                        
                        # 截断到相似长度，与fast-detect-gpt保持一致
                        ai_words = ai_generated.split()
                        human_words = human_text.split()
                        target_length = min(len(ai_words), len(human_words))
                        
                        ai_generated = ' '.join(ai_words[:target_length])
                        human_text = ' '.join(human_words[:target_length])
                        
                        result = {
                            'dataset': prompt['dataset'],
                            'prefix': prompt['prefix'],
                            'human_text': human_text,
                            'ai_generated': ai_generated,
                            'generation_config': generation_config,
                            'model': self.model_name
                        }
                        results.append(result)
                    except Exception as single_e:
                        print(f"Error processing single prompt: {single_e}")
                        continue
        
        return results
    
    def _save_incremental_results(self, results: List[Dict[str, Any]], 
                                 generation_config: Dict[str, Any], output_file: str):
        """保存增量结果"""
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            # 构建输出数据
            output_data = {
                'model': self.model_name,
                'dataset': results[0]['dataset'] if results else 'unknown',
                'generation_config': generation_config,
                'n_samples': len(results),
                'results': results,
                'status': 'in_progress',
                'last_updated': str(datetime.now())
            }
            
            # 写入临时文件，然后重命名（原子操作）
            temp_file = output_file + '.tmp'
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            
            # 原子重命名
            os.rename(temp_file, output_file)
            
        except Exception as e:
            print(f"Warning: Failed to save incremental results: {e}")


def main():
    parser = argparse.ArgumentParser(description='LLM Text Generation with Different Decoding Strategies')
    
    # 模型参数
    parser.add_argument('--model', type=str, required=True,
                        choices=['llama3-7b', 'mixtral-8x7b', 'qwen3-8b'],
                        help='Model name')
    parser.add_argument('--cache_dir', type=str, default='/mnt/data/users/qian_jiang/models',
                        help='Cache directory for models')
    
    # 数据参数
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['xsum', 'squad', 'writing', 'wmt16_en', 'wmt16_de'],
                        help='Dataset name')
    parser.add_argument('--n_samples', type=int, default=500,
                        help='Number of samples to generate')
    parser.add_argument('--data_dir', type=str, default='./data/prompts',
                        help='Directory containing prompt files')
    
    # 生成参数
    parser.add_argument('--do_sample', action='store_true', help='Use sampling')
    parser.add_argument('--temperature', type=float, default=0.8, help='Temperature for sampling')
    parser.add_argument('--top_p', type=float, default=None, help='Top-p sampling')
    parser.add_argument('--top_k', type=int, default=None, help='Top-k sampling')
    parser.add_argument('--num_beams', type=int, default=1, help='Number of beams for beam search')
    parser.add_argument('--repetition_penalty', type=float, default=1.0, help='Repetition penalty')
    
    # 输出参数
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Output directory for results')
    parser.add_argument('--exp_name', type=str, required=True,
                        help='Experiment name for output file')
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for inference')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 加载数据
    prompt_file = os.path.join(args.data_dir, f'{args.dataset}_prompts.json')
    if not os.path.exists(prompt_file):
        print(f"Prompt file not found: {prompt_file}")
        print("Generating prompts...")
        loader = DataLoader()
        if args.dataset == 'xsum':
            dataset_data = loader.load_xsum(args.n_samples)
        elif args.dataset == 'squad':
            dataset_data = loader.load_squad(args.n_samples)
        elif args.dataset == 'writing':
            dataset_data = loader.load_writing_prompts(args.n_samples)
        elif args.dataset == 'wmt16_en':
            dataset_data = loader.load_wmt16(args.n_samples, 'en')
        elif args.dataset == 'wmt16_de':
            dataset_data = loader.load_wmt16(args.n_samples, 'de')
        
        # 保存prompts
        os.makedirs(args.data_dir, exist_ok=True)
        with open(prompt_file, 'w', encoding='utf-8') as f:
            json.dump(dataset_data, f, ensure_ascii=False, indent=2)
    else:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            dataset_data = json.load(f)
    
    # 限制样本数量
    dataset_data = dataset_data[:args.n_samples]
    
    # 构建生成配置
    generation_config = {
        'do_sample': args.do_sample,
        'temperature': args.temperature if args.do_sample else 1.0,
        'num_beams': args.num_beams,
        'repetition_penalty': args.repetition_penalty
    }
    
    if args.top_p is not None:
        generation_config['top_p'] = args.top_p
    if args.top_k is not None:
        generation_config['top_k'] = args.top_k
    
    # 初始化模型
    inference = ModelInference(args.model, args.cache_dir, args.device)
    
    # 准备输出文件路径
    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, f'{args.exp_name}.json')
    
    # 处理数据集（带增量保存和批处理）
    print(f"Processing {len(dataset_data)} samples from {args.dataset}")
    print(f"Incremental saves every 100 samples to: {output_file}")
    print(f"Using batch size: {args.batch_size}")
    results = inference.process_dataset(dataset_data, generation_config, output_file, save_interval=100, batch_size=args.batch_size)
    
    # 保存最终完整结果
    output_data = {
        'model': args.model,
        'dataset': args.dataset,
        'generation_config': generation_config,
        'n_samples': len(results),
        'results': results,
        'status': 'completed',
        'last_updated': str(datetime.now())
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to {output_file}")
    print(f"Generated {len(results)} samples")
    
    # 打印统计信息
    if results:
        avg_human_length = np.mean([len(r['human_text'].split()) for r in results])
        avg_ai_length = np.mean([len(r['ai_generated'].split()) for r in results])
        print(f"Average human text length: {avg_human_length:.1f} words")
        print(f"Average AI generated length: {avg_ai_length:.1f} words")
        


if __name__ == "__main__":
    main()
