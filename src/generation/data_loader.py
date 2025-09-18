"""
数据加载和预处理脚本
支持XSum、WritingPrompts、SQuAD、WMT16数据集
"""

import os
import json
import random
import numpy as np
from datasets import load_dataset, load_from_disk
from typing import List, Dict, Any


class DataLoader:
    """数据加载器，用于加载和预处理不同数据集"""
    
    def __init__(self, cache_dir: str = "/mnt/data/users/qian_jiang/cache"):
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
    
    def load_xsum(self, n_samples: int = 500) -> List[Dict[str, Any]]:
        """加载XSum数据集"""
        print("Loading XSum dataset...")
        # 检查处理后的prompts是否已存在
        prompts_file = os.path.join(self.cache_dir, 'xsum_prompts.json')
        if os.path.exists(prompts_file):
            print(f"Loading cached XSum prompts from {prompts_file}")
            with open(prompts_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data[:n_samples]
        
        
        # 检查处理后的prompts是否已存在
        prompts_file = os.path.join(self.cache_dir, 'xsum_prompts.json')
        if os.path.exists(prompts_file):
            print(f"Loading cached XSum prompts from {prompts_file}")
            with open(prompts_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data[:n_samples]
        
        # 尝试从本地缓存加载
        local_path = os.path.join(self.cache_dir, 'xsum_dataset')
        if os.path.exists(local_path):
            dataset = load_from_disk(local_path)
        else:
            try:
                dataset = load_dataset('xsum', split='test', cache_dir=self.cache_dir, trust_remote_code=True)
                dataset.save_to_disk(local_path)
            except Exception as e:
                print(f"Warning: Could not load XSum dataset: {e}")
                # 使用CNN/DailyMail作为替代
                dataset = load_dataset('cnn_dailymail', '3.0.0', split='test[:1000]', cache_dir=self.cache_dir, trust_remote_code=True)
        
        # 处理数据
        data = []
        indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
        
        for idx in indices:
            item = dataset[idx]
            # 获取前30个token作为prefix（约30个词）
            if 'document' in item:
                document = item['document']
            elif 'article' in item:
                document = item['article']
            else:
                continue
                
            words = document.split()
            
            # 按照Fast-DetectGPT标准：保留超过250词的长文本
            if len(words) > 250:
                # 使用前30个词作为prefix（与Fast-DetectGPT一致）
                prefix = ' '.join(words[:30])
                # 构建prompt
                prompt = {
                    'dataset': 'xsum',
                    'prefix': prefix,
                    'full_text': document,
                    'system_prompt': 'You are a News writer.',
                    'user_prompt': f'Please write an article with about 150 words starting exactly with: {prefix}',
                    'expected_length': 150
                }
                data.append(prompt)
        
        # 缓存处理后的prompts
        with open(prompts_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return data
    
    def load_writing_prompts(self, n_samples: int = 500) -> List[Dict[str, Any]]:
        """加载WritingPrompts数据集"""
        print("Loading WritingPrompts dataset...")
        
        # 检查处理后的prompts是否已存在
        prompts_file = os.path.join(self.cache_dir, 'writing_prompts.json')
        if os.path.exists(prompts_file):
            print(f"Loading cached WritingPrompts from {prompts_file}")
            with open(prompts_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data[:n_samples]
        
        # WritingPrompts需要特殊处理
        local_path = os.path.join(self.cache_dir, 'writing_prompts_dataset')
        
        if os.path.exists(local_path):
            dataset = load_from_disk(local_path)
        else:
            # 尝试从HuggingFace加载，使用更稳定的数据集
            try:
                # 尝试使用writing prompts数据集
                dataset = load_dataset('writingprompts', split='train[:1000]', cache_dir=self.cache_dir, trust_remote_code=True)
                dataset.save_to_disk(local_path)
            except Exception as e:
                print(f"Warning: Could not load WritingPrompts dataset: {e}")
                print("Using CNN/DailyMail as alternative...")
                # 使用CNN/DailyMail作为替代
                dataset = load_dataset('cnn_dailymail', '3.0.0', split='train[:1000]', cache_dir=self.cache_dir, trust_remote_code=True)
        
        data = []
        indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
        
        for idx in indices:
            item = dataset[idx]
            
            # 获取文本内容
            if 'story' in item:
                text = item['story']
            elif 'article' in item:
                text = item['article']
            elif 'text' in item:
                text = item['text']
            else:
                continue
            
            if isinstance(text, list):
                text = ' '.join(text)
            
            words = text.split()
            
            # 按照Fast-DetectGPT标准：保留超过250词的长文本
            if len(words) > 250:
                # 使用前30个词作为prefix（与Fast-DetectGPT一致）
                prefix = ' '.join(words[:30])
                prompt = {
                    'dataset': 'writing',
                    'prefix': prefix,
                    'full_text': text,
                    'system_prompt': 'You are a Fiction writer.',
                    'user_prompt': f'Please write an article with about 150 words starting exactly with: {prefix}',
                    'expected_length': 150
                }
                data.append(prompt)
        
        # 缓存处理后的prompts
        with open(prompts_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return data
    
    def load_squad(self, n_samples: int = 500) -> List[Dict[str, Any]]:
        """加载SQuAD数据集"""
        print("Loading SQuAD dataset...")
        
        # 检查处理后的prompts是否已存在
        prompts_file = os.path.join(self.cache_dir, 'squad_prompts.json')
        if os.path.exists(prompts_file):
            print(f"Loading cached SQuAD prompts from {prompts_file}")
            with open(prompts_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data[:n_samples]
        
        local_path = os.path.join(self.cache_dir, 'squad_dataset')
        if os.path.exists(local_path):
            dataset = load_from_disk(local_path)
        else:
            dataset = load_dataset('squad', split='validation', cache_dir=self.cache_dir, trust_remote_code=True)
            dataset.save_to_disk(local_path)
        
        data = []
        indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
        
        for idx in indices:
            item = dataset[idx]
            context = item['context']
            words = context.split()
            
            # 按照Fast-DetectGPT标准：保留超过250词的长文本
            if len(words) > 250:
                # 使用前30个词作为prefix（与Fast-DetectGPT一致）
                prefix = ' '.join(words[:30])
                prompt = {
                    'dataset': 'squad',
                    'prefix': prefix,
                    'full_text': context,
                    'system_prompt': 'You are a Technical writer.',
                    'user_prompt': f'Please write an article with about 150 words starting exactly with: {prefix}',
                    'expected_length': 150
                }
                data.append(prompt)
        
        # 缓存处理后的prompts
        with open(prompts_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return data
    
    def load_wmt16(self, n_samples: int = 500, language: str = 'en') -> List[Dict[str, Any]]:
        """加载WMT16数据集（英语或德语）"""
        print(f"Loading WMT16 dataset ({language})...")
        
        # 检查处理后的prompts是否已存在
        prompts_file = os.path.join(self.cache_dir, f'wmt16_{language}_prompts.json')
        if os.path.exists(prompts_file):
            print(f"Loading cached WMT16 {language} prompts from {prompts_file}")
            with open(prompts_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data[:n_samples]
        
        local_path = os.path.join(self.cache_dir, f'wmt16_{language}_dataset')
        if os.path.exists(local_path):
            dataset = load_from_disk(local_path)
        else:
            dataset = load_dataset('wmt16', 'de-en', split='test', cache_dir=self.cache_dir, trust_remote_code=True)
            dataset.save_to_disk(local_path)
        
        data = []
        indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
        
        for idx in indices:
            item = dataset[idx]
            text = item['translation'][language]
            words = text.split()
            
            # 按照Fast-DetectGPT标准：100-150词的文本长度
            # 这确保有足够内容在prefix后继续生成，避免prefix=full_text的问题
            if 100 <= len(words) <= 150:
                # 使用Fast-DetectGPT的方法：将文本tokenize后取前30个token作为prefix
                # 但为了简化，我们先用前30个词作为近似
                prefix_length = min(30, len(words) // 2)  # 最多30词，且不超过文本长度的一半
                prefix = ' '.join(words[:prefix_length])
                
                if language == 'en':
                    system_prompt = 'You are an English writer.'
                    user_prompt = f'Please write an article with about 150 words starting exactly with: {prefix}'
                else:
                    system_prompt = 'Du bist ein deutscher Schriftsteller.'
                    user_prompt = f'Bitte schreibe einen Artikel mit etwa 150 Wörtern, der genau so beginnt: {prefix}'
                
                prompt = {
                    'dataset': f'wmt16_{language}',
                    'prefix': prefix,
                    'full_text': text,
                    'system_prompt': system_prompt,
                    'user_prompt': user_prompt,
                    'expected_length': 150
                }
                data.append(prompt)
        
        # 缓存处理后的prompts
        with open(prompts_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return data
    
    def load_all_datasets(self, n_samples_per_dataset: int = 500) -> Dict[str, List[Dict[str, Any]]]:
        """加载所有数据集"""
        all_data = {}
        
        # 加载各个数据集
        try:
            all_data['xsum'] = self.load_xsum(n_samples_per_dataset)
        except Exception as e:
            print(f"Failed to load XSum: {e}")
            all_data['xsum'] = []
            
        try:
            all_data['squad'] = self.load_squad(n_samples_per_dataset)
        except Exception as e:
            print(f"Failed to load SQuAD: {e}")
            all_data['squad'] = []
            
        try:
            all_data['writing'] = self.load_writing_prompts(n_samples_per_dataset)
        except Exception as e:
            print(f"Failed to load WritingPrompts: {e}")
            all_data['writing'] = []
            
        try:
            all_data['wmt16_en'] = self.load_wmt16(n_samples_per_dataset, 'en')
        except Exception as e:
            print(f"Failed to load WMT16 EN: {e}")
            all_data['wmt16_en'] = []
            
        try:
            all_data['wmt16_de'] = self.load_wmt16(n_samples_per_dataset, 'de')
        except Exception as e:
            print(f"Failed to load WMT16 DE: {e}")
            all_data['wmt16_de'] = []
        
        return all_data
    
    def save_prompts(self, data: Dict[str, List[Dict[str, Any]]], output_dir: str):
        """保存处理后的prompts到文件"""
        os.makedirs(output_dir, exist_ok=True)
        
        for dataset_name, dataset_data in data.items():
            if dataset_data:  # 只保存非空数据集
                output_file = os.path.join(output_dir, f'{dataset_name}_prompts.json')
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(dataset_data, f, ensure_ascii=False, indent=2)
                print(f"Saved {len(dataset_data)} prompts to {output_file}")


if __name__ == "__main__":
    # 测试数据加载器
    loader = DataLoader()
    
    # 加载所有数据集
    all_data = loader.load_all_datasets(n_samples_per_dataset=500)
    
    # 保存prompts
    output_dir = "/home/xiuying.chen/qian_jiang/decoder_text_detection/data/prompts"
    loader.save_prompts(all_data, output_dir)
    
    # 打印统计信息
    for dataset_name, dataset_data in all_data.items():
        print(f"{dataset_name}: {len(dataset_data)} samples")
