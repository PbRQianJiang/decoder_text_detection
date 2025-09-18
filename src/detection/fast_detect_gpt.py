"""
Fast-DetectGPT检测器实现
用于检测AI生成的文本
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.stats import norm


class FastDetectGPT:
    """Fast-DetectGPT检测器"""
    
    def __init__(self, 
                 scoring_model_name: str,
                 sampling_model_name: str = None,
                 device: str = "cuda",
                 cache_dir: str = "/mnt/data/users/qian_jiang/models"):
        """
        初始化检测器
        
        Args:
            scoring_model_name: 评分模型名称
            sampling_model_name: 采样模型名称（如果为None，则使用scoring_model）
            device: 设备类型
            cache_dir: 模型缓存目录
        """
        self.device = device
        self.cache_dir = cache_dir
        
        # 加载评分模型
        self.scoring_tokenizer = AutoTokenizer.from_pretrained(
            scoring_model_name, 
            cache_dir=cache_dir,
            trust_remote_code=True
        )
        self.scoring_model = AutoModelForCausalLM.from_pretrained(
            scoring_model_name,
            cache_dir=cache_dir,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        self.scoring_model.eval()
        
        # 加载采样模型（如果不同）
        if sampling_model_name and sampling_model_name != scoring_model_name:
            self.sampling_tokenizer = AutoTokenizer.from_pretrained(
                sampling_model_name,
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            self.sampling_model = AutoModelForCausalLM.from_pretrained(
                sampling_model_name,
                cache_dir=cache_dir,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            self.sampling_model.eval()
        else:
            self.sampling_tokenizer = self.scoring_tokenizer
            self.sampling_model = self.scoring_model
    
    def compute_discrepancy(self, text: str) -> float:
        """
        计算文本的差异度分数
        
        Args:
            text: 输入文本
            
        Returns:
            差异度分数
        """
        # TODO: 实现Fast-DetectGPT的核心算法
        # 这里需要实现采样差异度计算
        pass
    
    def detect(self, text: str) -> Dict[str, float]:
        """
        检测文本是否为AI生成
        
        Args:
            text: 输入文本
            
        Returns:
            包含检测结果的字典
        """
        discrepancy = self.compute_discrepancy(text)
        
        # 计算概率（这里需要根据实际的分布参数调整）
        # 这些参数应该通过在验证集上统计得出
        prob_ai = self._compute_probability(discrepancy)
        
        return {
            'discrepancy': discrepancy,
            'probability_ai': prob_ai,
            'is_ai_generated': prob_ai > 0.5
        }
    
    def _compute_probability(self, discrepancy: float) -> float:
        """
        根据差异度计算AI生成的概率
        
        Args:
            discrepancy: 差异度分数
            
        Returns:
            AI生成的概率
        """
        # 这里使用简化的正态分布模型
        # 实际应该根据数据统计得出
        mu_human = 0.0
        sigma_human = 1.0
        mu_ai = 2.0
        sigma_ai = 1.5
        
        pdf_human = norm.pdf(discrepancy, loc=mu_human, scale=sigma_human)
        pdf_ai = norm.pdf(discrepancy, loc=mu_ai, scale=sigma_ai)
        
        # 贝叶斯公式（假设先验概率相等）
        prob_ai = pdf_ai / (pdf_human + pdf_ai)
        
        return prob_ai
