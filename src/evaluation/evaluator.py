"""
模型评估器
包含各种评估指标和方法
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict

# 导入自定义模块
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.transformer import SmallTransformerLM
from src.models.reward_model import RewardModel
from src.models.model_utils import load_model
from src.data.tokenizer import SimpleTokenizer, load_tokenizer


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model: torch.nn.Module, tokenizer: SimpleTokenizer, 
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            model: 要评估的模型
            tokenizer: tokenizer实例
            device: 设备
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        self.model.eval()
        
    def compute_perplexity(self, texts: List[str]) -> float:
        """
        计算困惑度
        Args:
            texts: 文本列表
        Returns:
            平均困惑度
        """
        total_loss = 0.0
        total_tokens = 0
        
        self.model.eval()
        
        with torch.no_grad():
            for text in tqdm(texts, desc="计算困惑度"):
                # 编码文本
                token_ids = self.tokenizer.encode(text, add_special_tokens=True)
                
                if len(token_ids) < 2:
                    continue
                
                # 创建输入和标签
                input_ids = torch.tensor([token_ids[:-1]], dtype=torch.long).to(self.device)
                labels = torch.tensor([token_ids[1:]], dtype=torch.long).to(self.device)
                
                # 前向传播
                logits = self.model(input_ids)
                
                # 计算损失
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    reduction='sum'
                )
                
                total_loss += loss.item()
                total_tokens += labels.numel()
        
        # 计算平均损失和困惑度
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def evaluate_generation_quality(self, prompts: List[str], max_new_tokens: int = 50) -> Dict[str, Any]:
        """
        评估生成质量
        Args:
            prompts: 提示列表
            max_new_tokens: 最大生成token数
        Returns:
            评估结果字典
        """
        self.model.eval()
        
        results = {
            'responses': [],
            'response_lengths': [],
            'unique_responses': set(),
            'avg_length': 0.0,
            'diversity_ratio': 0.0
        }
        
        with torch.no_grad():
            for prompt in tqdm(prompts, desc="评估生成质量"):
                # 编码提示
                input_ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=True)], 
                                       dtype=torch.long).to(self.device)
                
                # 生成回答
                generated_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=0.8,
                    top_p=0.9,
                    do_sample=True
                )
                
                # 解码生成的文本
                generated_text = self.tokenizer.decode(generated_ids[0].tolist())
                
                # 提取回答部分
                if prompt in generated_text:
                    response = generated_text.split(prompt, 1)[-1].strip()
                else:
                    response = generated_text
                
                results['responses'].append(response)
                results['response_lengths'].append(len(response))
                results['unique_responses'].add(response)
        
        # 计算统计信息
        results['avg_length'] = np.mean(results['response_lengths'])
        results['diversity_ratio'] = len(results['unique_responses']) / len(results['responses'])
        
        return results
    
    def evaluate_instruction_following(self, test_data: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        评估指令跟随能力
        Args:
            test_data: 测试数据，包含instruction和expected_response
        Returns:
            评估结果
        """
        self.model.eval()
        
        results = {
            'responses': [],
            'scores': [],
            'avg_score': 0.0
        }
        
        with torch.no_grad():
            for item in tqdm(test_data, desc="评估指令跟随"):
                instruction = item['instruction']
                expected = item.get('expected_response', '')
                
                # 编码指令
                input_ids = torch.tensor([self.tokenizer.encode(instruction, add_special_tokens=True)], 
                                       dtype=torch.long).to(self.device)
                
                # 生成回答
                generated_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=100,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True
                )
                
                # 解码生成的文本
                generated_text = self.tokenizer.decode(generated_ids[0].tolist())
                
                # 提取回答部分
                if instruction in generated_text:
                    response = generated_text.split(instruction, 1)[-1].strip()
                else:
                    response = generated_text
                
                # 简单的评分（基于长度和关键词匹配）
                score = self._score_response(instruction, response, expected)
                
                results['responses'].append(response)
                results['scores'].append(score)
        
        results['avg_score'] = np.mean(results['scores'])
        
        return results
    
    def _score_response(self, instruction: str, response: str, expected: str = '') -> float:
        """
        简单的回答评分函数
        Args:
            instruction: 指令
            response: 生成的回答
            expected: 期望的回答（可选）
        Returns:
            评分 (0-1)
        """
        score = 0.0
        
        # 长度评分（不能太短或太长）
        if 10 <= len(response) <= 200:
            score += 0.3
        elif 5 <= len(response) <= 300:
            score += 0.2
        
        # 相关性评分（简单的关键词匹配）
        instruction_words = set(instruction.lower().split())
        response_words = set(response.lower().split())
        
        if instruction_words & response_words:
            score += 0.3
        
        # 完整性评分（是否包含句号等）
        if any(punct in response for punct in ['。', '.', '！', '!', '？', '?']):
            score += 0.2
        
        # 与期望回答的相似性（如果提供）
        if expected:
            expected_words = set(expected.lower().split())
            overlap = len(response_words & expected_words) / max(len(expected_words), 1)
            score += 0.2 * overlap
        
        return min(score, 1.0)
    
    def compare_models(self, other_evaluator: 'ModelEvaluator', 
                      test_prompts: List[str]) -> Dict[str, Any]:
        """
        比较两个模型
        Args:
            other_evaluator: 另一个评估器
            test_prompts: 测试提示
        Returns:
            比较结果
        """
        print("比较模型性能...")
        
        # 评估当前模型
        results1 = self.evaluate_generation_quality(test_prompts)
        
        # 评估另一个模型
        results2 = other_evaluator.evaluate_generation_quality(test_prompts)
        
        comparison = {
            'model1': {
                'avg_length': results1['avg_length'],
                'diversity_ratio': results1['diversity_ratio']
            },
            'model2': {
                'avg_length': results2['avg_length'],
                'diversity_ratio': results2['diversity_ratio']
            },
            'comparison': {
                'length_diff': results1['avg_length'] - results2['avg_length'],
                'diversity_diff': results1['diversity_ratio'] - results2['diversity_ratio']
            }
        }
        
        return comparison
    
    def generate_evaluation_report(self, test_data: Dict[str, Any], 
                                 save_path: str = None) -> Dict[str, Any]:
        """
        生成评估报告
        Args:
            test_data: 测试数据
            save_path: 保存路径
        Returns:
            评估报告
        """
        report = {
            'model_info': {
                'vocab_size': len(self.tokenizer.vocab),
                'device': str(self.device)
            },
            'evaluations': {}
        }
        
        # 困惑度评估
        if 'perplexity_texts' in test_data:
            print("计算困惑度...")
            perplexity = self.compute_perplexity(test_data['perplexity_texts'])
            report['evaluations']['perplexity'] = perplexity
        
        # 生成质量评估
        if 'generation_prompts' in test_data:
            print("评估生成质量...")
            generation_results = self.evaluate_generation_quality(test_data['generation_prompts'])
            report['evaluations']['generation_quality'] = {
                'avg_length': generation_results['avg_length'],
                'diversity_ratio': generation_results['diversity_ratio'],
                'sample_responses': generation_results['responses'][:5]  # 保存前5个样本
            }
        
        # 指令跟随评估
        if 'instruction_data' in test_data:
            print("评估指令跟随能力...")
            instruction_results = self.evaluate_instruction_following(test_data['instruction_data'])
            report['evaluations']['instruction_following'] = {
                'avg_score': instruction_results['avg_score'],
                'sample_responses': [
                    {
                        'instruction': test_data['instruction_data'][i]['instruction'],
                        'response': instruction_results['responses'][i],
                        'score': instruction_results['scores'][i]
                    }
                    for i in range(min(5, len(instruction_results['responses'])))
                ]
            }
        
        # 保存报告
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"评估报告已保存到: {save_path}")
        
        return report


def load_model_for_evaluation(model_path: str, config_path: str, 
                            device: torch.device = torch.device('cpu')) -> Tuple[torch.nn.Module, SimpleTokenizer]:
    """
    加载模型用于评估
    Args:
        model_path: 模型路径
        config_path: 配置文件路径
        device: 设备
    Returns:
        模型和tokenizer
    """
    # 加载tokenizer
    tokenizer_path = "data/processed/tokenizer.pkl"
    tokenizer = load_tokenizer(tokenizer_path)
    
    # 创建模型
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    model_config = config['model']
    model = SmallTransformerLM(
        vocab_size=model_config['vocab_size'],
        d_model=model_config['d_model'],
        n_heads=model_config['n_heads'],
        n_layers=model_config['n_layers'],
        d_ff=model_config['d_ff'],
        max_seq_len=model_config['max_seq_len'],
        dropout=model_config['dropout']
    )
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    return model, tokenizer
