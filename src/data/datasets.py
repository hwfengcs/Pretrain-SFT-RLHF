"""
数据集类定义
包含预训练、SFT、RLHF等不同阶段的数据集
"""

import torch
from torch.utils.data import Dataset, DataLoader
import json
import os
from typing import List, Dict, Any, Optional, Tuple
from .tokenizer import SimpleTokenizer


class PretrainDataset(Dataset):
    """预训练数据集 - 用于语言建模任务"""
    
    def __init__(self, texts: List[str], tokenizer: SimpleTokenizer, 
                 max_length: int = 512, stride: int = 256):
        """
        Args:
            texts: 文本列表
            tokenizer: tokenizer实例
            max_length: 最大序列长度
            stride: 滑动窗口步长
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        # 处理文本，创建训练样本
        self.samples = []
        self._process_texts(texts)
        
    def _process_texts(self, texts: List[str]):
        """处理文本，创建滑动窗口样本"""
        print("处理预训练文本...")

        for text in texts:
            # 编码文本
            token_ids = self.tokenizer.encode(text, add_special_tokens=True)

            # 如果文本太短，直接填充到max_length
            if len(token_ids) < self.max_length:
                # 填充到max_length
                padded = token_ids + [self.tokenizer.pad_token_id] * (self.max_length - len(token_ids))
                self.samples.append(padded)
            else:
                # 创建滑动窗口样本
                for i in range(0, len(token_ids) - self.max_length + 1, self.stride):
                    sample = token_ids[i:i + self.max_length]
                    if len(sample) == self.max_length:
                        self.samples.append(sample)

        print(f"创建了 {len(self.samples)} 个预训练样本")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # 输入是前n-1个token，标签是后n-1个token
        input_ids = torch.tensor(sample[:-1], dtype=torch.long)
        labels = torch.tensor(sample[1:], dtype=torch.long)

        # 创建attention mask (1表示真实token，0表示padding)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[input_ids == self.tokenizer.pad_token_id] = 0

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


class SFTDataset(Dataset):
    """监督微调数据集 - 用于指令跟随任务"""
    
    def __init__(self, data: List[Dict[str, str]], tokenizer: SimpleTokenizer, 
                 max_input_length: int = 256, max_output_length: int = 256):
        """
        Args:
            data: 包含instruction和response的字典列表
            tokenizer: tokenizer实例
            max_input_length: 最大输入长度
            max_output_length: 最大输出长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        
        print(f"SFT数据集包含 {len(self.data)} 个样本")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        instruction = item['instruction']
        response = item['response']
        
        # 编码指令和回答
        instruction_ids = self.tokenizer.encode(instruction, add_special_tokens=False)
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)
        
        # 截断
        if len(instruction_ids) > self.max_input_length:
            instruction_ids = instruction_ids[:self.max_input_length]
        
        if len(response_ids) > self.max_output_length - 1:  # 为EOS留空间
            response_ids = response_ids[:self.max_output_length - 1]
        
        # 添加特殊token
        input_ids = [self.tokenizer.bos_token_id] + instruction_ids
        target_ids = response_ids + [self.tokenizer.eos_token_id]
        
        # 组合输入和目标
        full_input_ids = input_ids + target_ids
        
        # 创建标签（只对回答部分计算损失）
        labels = [-100] * len(input_ids) + target_ids  # -100表示忽略损失计算
        
        return {
            'input_ids': torch.tensor(full_input_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }


class PreferenceDataset(Dataset):
    """偏好数据集 - 用于奖励模型训练"""
    
    def __init__(self, data: List[Dict[str, Any]], tokenizer: SimpleTokenizer, 
                 max_length: int = 512):
        """
        Args:
            data: 包含prompt、chosen、rejected的字典列表
            tokenizer: tokenizer实例
            max_length: 最大序列长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        print(f"偏好数据集包含 {len(self.data)} 个样本")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        prompt = item['prompt']
        chosen = item['chosen']
        rejected = item['rejected']
        
        # 编码选择和拒绝的回答
        chosen_text = prompt + " " + chosen
        rejected_text = prompt + " " + rejected
        
        chosen_encoded = self.tokenizer.encode_batch(
            [chosen_text], max_length=self.max_length, padding=True, truncation=True
        )
        rejected_encoded = self.tokenizer.encode_batch(
            [rejected_text], max_length=self.max_length, padding=True, truncation=True
        )
        
        return {
            'chosen_input_ids': torch.tensor(chosen_encoded['input_ids'][0], dtype=torch.long),
            'chosen_attention_mask': torch.tensor(chosen_encoded['attention_mask'][0], dtype=torch.long),
            'rejected_input_ids': torch.tensor(rejected_encoded['input_ids'][0], dtype=torch.long),
            'rejected_attention_mask': torch.tensor(rejected_encoded['attention_mask'][0], dtype=torch.long)
        }


class PPODataset(Dataset):
    """PPO训练数据集 - 用于强化学习训练"""
    
    def __init__(self, prompts: List[str], tokenizer: SimpleTokenizer, 
                 max_length: int = 256):
        """
        Args:
            prompts: 提示列表
            tokenizer: tokenizer实例
            max_length: 最大长度
        """
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        print(f"PPO数据集包含 {len(self.prompts)} 个提示")
    
    def __len__(self) -> int:
        return len(self.prompts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        prompt = self.prompts[idx]

        # 编码prompt，不进行padding，保持原始长度
        encoded = self.tokenizer.encode_batch(
            [prompt], max_length=self.max_length, padding=False, truncation=True
        )

        return {
            'input_ids': torch.tensor(encoded['input_ids'][0], dtype=torch.long),
            'attention_mask': torch.tensor(encoded['attention_mask'][0], dtype=torch.long)
        }


def ppo_collate_fn(batch):
    """
    PPO数据集的collate函数 - 处理不同长度的prompt
    """
    input_ids = [item['input_ids'] for item in batch]
    attention_masks = [item['attention_mask'] for item in batch]

    # 找到最大长度
    max_len = max(len(ids) for ids in input_ids)

    # Padding到相同长度
    padded_input_ids = []
    padded_attention_masks = []

    for ids, mask in zip(input_ids, attention_masks):
        pad_len = max_len - len(ids)
        if pad_len > 0:
            # 使用pad_token_id (0) 进行padding
            padded_ids = torch.cat([ids, torch.zeros(pad_len, dtype=torch.long)])
            padded_mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])
        else:
            padded_ids = ids
            padded_mask = mask

        padded_input_ids.append(padded_ids)
        padded_attention_masks.append(padded_mask)

    return {
        'input_ids': torch.stack(padded_input_ids),
        'attention_mask': torch.stack(padded_attention_masks)
    }


def sft_collate_fn(batch):
    """
    SFT数据集的自定义collate函数，处理不同长度的序列
    """
    # 获取批次中的最大长度
    max_len = max(len(item['input_ids']) for item in batch)

    # 填充序列
    input_ids = []
    labels = []
    attention_mask = []

    for item in batch:
        seq_len = len(item['input_ids'])
        pad_len = max_len - seq_len

        # 填充input_ids和labels
        padded_input_ids = torch.cat([
            item['input_ids'],
            torch.full((pad_len,), 0, dtype=torch.long)  # 使用pad_token_id=0填充
        ])
        padded_labels = torch.cat([
            item['labels'],
            torch.full((pad_len,), -100, dtype=torch.long)  # 填充部分不计算损失
        ])

        # 创建attention_mask
        attn_mask = torch.cat([
            torch.ones(seq_len, dtype=torch.long),
            torch.zeros(pad_len, dtype=torch.long)
        ])

        input_ids.append(padded_input_ids)
        labels.append(padded_labels)
        attention_mask.append(attn_mask)

    return {
        'input_ids': torch.stack(input_ids),
        'labels': torch.stack(labels),
        'attention_mask': torch.stack(attention_mask)
    }


def create_dataloader(dataset: Dataset, batch_size: int = 8, shuffle: bool = True,
                     num_workers: int = 0, collate_fn=None) -> DataLoader:
    """
    创建数据加载器
    Args:
        dataset: 数据集
        batch_size: 批次大小
        shuffle: 是否打乱
        num_workers: 工作进程数
        collate_fn: 自定义的collate函数
    Returns:
        数据加载器
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,  # CPU训练不需要pin_memory
        collate_fn=collate_fn
    )


def load_json_data(file_path: str) -> List[Dict[str, Any]]:
    """
    加载JSON格式的数据
    Args:
        file_path: 文件路径
    Returns:
        数据列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"从 {file_path} 加载了 {len(data)} 条数据")
    return data


def load_text_data(file_path: str) -> List[str]:
    """
    加载文本数据
    Args:
        file_path: 文件路径
    Returns:
        文本列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        texts = f.readlines()
    
    # 清理文本
    texts = [text.strip() for text in texts if text.strip()]
    
    print(f"从 {file_path} 加载了 {len(texts)} 行文本")
    return texts
