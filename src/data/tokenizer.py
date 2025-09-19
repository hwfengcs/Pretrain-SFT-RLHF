"""
简单的Tokenizer实现
包含BPE tokenizer和基础的文本处理功能
"""

import re
import json
import pickle
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional
import os


class SimpleTokenizer:
    """简单的字符级tokenizer，适合小规模实验"""
    
    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.inverse_vocab = {}
        
        # 特殊token
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
        # 特殊token的ID
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.bos_token_id = 2
        self.eos_token_id = 3
        
    def _preprocess_text(self, text: str) -> str:
        """预处理文本"""
        # 基础清理
        text = text.strip()
        # 规范化空白字符
        text = re.sub(r'\s+', ' ', text)
        return text
    
    def train(self, texts: List[str], save_path: Optional[str] = None):
        """
        训练tokenizer
        Args:
            texts: 训练文本列表
            save_path: 保存路径
        """
        print("开始训练tokenizer...")
        
        # 预处理文本
        processed_texts = [self._preprocess_text(text) for text in texts]
        
        # 统计字符频率
        char_counter = Counter()
        for text in processed_texts:
            char_counter.update(text)
        
        # 构建词汇表
        self.vocab = {}
        self.inverse_vocab = {}
        
        # 添加特殊token
        for i, token in enumerate(self.special_tokens):
            self.vocab[token] = i
            self.inverse_vocab[i] = token
        
        # 添加最常见的字符
        most_common_chars = char_counter.most_common(self.vocab_size - len(self.special_tokens))
        
        for i, (char, freq) in enumerate(most_common_chars):
            token_id = len(self.special_tokens) + i
            self.vocab[char] = token_id
            self.inverse_vocab[token_id] = char
        
        print(f"词汇表大小: {len(self.vocab)}")
        print(f"最常见的10个字符: {most_common_chars[:10]}")
        
        if save_path:
            self.save(save_path)
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        编码文本为token ID列表
        Args:
            text: 输入文本
            add_special_tokens: 是否添加特殊token
        Returns:
            token ID列表
        """
        text = self._preprocess_text(text)
        
        token_ids = []
        
        if add_special_tokens:
            token_ids.append(self.bos_token_id)
        
        for char in text:
            token_id = self.vocab.get(char, self.unk_token_id)
            token_ids.append(token_id)
        
        if add_special_tokens:
            token_ids.append(self.eos_token_id)
        
        return token_ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        解码token ID列表为文本
        Args:
            token_ids: token ID列表
            skip_special_tokens: 是否跳过特殊token
        Returns:
            解码后的文本
        """
        tokens = []
        
        for token_id in token_ids:
            if token_id in self.inverse_vocab:
                token = self.inverse_vocab[token_id]
                if skip_special_tokens and token in self.special_tokens:
                    continue
                tokens.append(token)
            else:
                if not skip_special_tokens:
                    tokens.append(self.unk_token)
        
        return ''.join(tokens)
    
    def encode_batch(self, texts: List[str], max_length: Optional[int] = None, 
                    padding: bool = True, truncation: bool = True) -> Dict[str, List[List[int]]]:
        """
        批量编码
        Args:
            texts: 文本列表
            max_length: 最大长度
            padding: 是否填充
            truncation: 是否截断
        Returns:
            包含input_ids和attention_mask的字典
        """
        encoded_batch = []
        
        for text in texts:
            token_ids = self.encode(text)
            
            # 截断
            if truncation and max_length and len(token_ids) > max_length:
                token_ids = token_ids[:max_length-1] + [self.eos_token_id]
            
            encoded_batch.append(token_ids)
        
        # 创建attention masks
        attention_masks = []
        for token_ids in encoded_batch:
            attention_mask = [1] * len(token_ids)
            attention_masks.append(attention_mask)

        # 填充
        if padding and max_length:
            for i, token_ids in enumerate(encoded_batch):
                # 填充到max_length
                if len(token_ids) < max_length:
                    pad_length = max_length - len(token_ids)
                    token_ids.extend([self.pad_token_id] * pad_length)
                    attention_masks[i].extend([0] * pad_length)

                encoded_batch[i] = token_ids

        return {
            'input_ids': encoded_batch,
            'attention_mask': attention_masks
        }
    
    def save(self, save_path: str):
        """保存tokenizer"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        tokenizer_data = {
            'vocab': self.vocab,
            'inverse_vocab': self.inverse_vocab,
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens,
            'pad_token_id': self.pad_token_id,
            'unk_token_id': self.unk_token_id,
            'bos_token_id': self.bos_token_id,
            'eos_token_id': self.eos_token_id
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(tokenizer_data, f)
        
        print(f"Tokenizer已保存到: {save_path}")
    
    def load(self, load_path: str):
        """加载tokenizer"""
        with open(load_path, 'rb') as f:
            tokenizer_data = pickle.load(f)
        
        self.vocab = tokenizer_data['vocab']
        self.inverse_vocab = tokenizer_data['inverse_vocab']
        self.vocab_size = tokenizer_data['vocab_size']
        self.special_tokens = tokenizer_data['special_tokens']
        self.pad_token_id = tokenizer_data['pad_token_id']
        self.unk_token_id = tokenizer_data['unk_token_id']
        self.bos_token_id = tokenizer_data['bos_token_id']
        self.eos_token_id = tokenizer_data['eos_token_id']
        
        print(f"Tokenizer已从 {load_path} 加载")
        print(f"词汇表大小: {len(self.vocab)}")


def create_tokenizer_from_texts(texts: List[str], vocab_size: int = 8000, 
                               save_path: Optional[str] = None) -> SimpleTokenizer:
    """
    从文本创建并训练tokenizer
    Args:
        texts: 训练文本列表
        vocab_size: 词汇表大小
        save_path: 保存路径
    Returns:
        训练好的tokenizer
    """
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    tokenizer.train(texts, save_path)
    return tokenizer


def load_tokenizer(load_path: str) -> SimpleTokenizer:
    """
    加载已保存的tokenizer
    Args:
        load_path: tokenizer文件路径
    Returns:
        加载的tokenizer
    """
    tokenizer = SimpleTokenizer()
    tokenizer.load(load_path)
    return tokenizer
