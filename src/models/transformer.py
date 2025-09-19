"""
小型Transformer模型实现
适合CPU训练的轻量级架构，参数量约300万
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """位置编码模块"""
    
    def __init__(self, d_model: int, max_seq_len: int = 512):
        super().__init__()
        self.d_model = d_model
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # 计算div_term用于sin和cos
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        # 注册为buffer，不参与梯度更新
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [seq_len, batch_size, d_model]
        Returns:
            位置编码后的张量
        """
        seq_len = x.size(0)

        # 如果序列长度超过当前位置编码矩阵，动态扩展
        if seq_len > self.pe.size(0):
            self._extend_pe(seq_len)

        return x + self.pe[:seq_len, :]

    def _extend_pe(self, new_max_len: int):
        """动态扩展位置编码矩阵"""
        old_max_len = self.pe.size(0)

        # 创建新的位置编码矩阵
        pe = torch.zeros(new_max_len, self.d_model, device=self.pe.device, dtype=self.pe.dtype)

        # 复制原有的位置编码
        pe[:old_max_len] = self.pe.squeeze(1)

        # 计算新位置的编码
        position = torch.arange(old_max_len, new_max_len, dtype=torch.float, device=self.pe.device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device=self.pe.device).float() *
                           (-math.log(10000.0) / self.d_model))

        pe[old_max_len:, 0::2] = torch.sin(position * div_term)
        pe[old_max_len:, 1::2] = torch.cos(position * div_term)

        # 更新位置编码矩阵
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # 线性变换层
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            query, key, value: [seq_len, batch_size, d_model]
            mask: 注意力掩码
        Returns:
            注意力输出: [seq_len, batch_size, d_model]
        """
        seq_len, batch_size, d_model = query.size()
        
        # 线性变换并重塑为多头格式
        # 目标形状: [batch_size, n_heads, seq_len, d_k]
        Q = self.w_q(query).view(seq_len, batch_size, self.n_heads, self.d_k).permute(1, 2, 0, 3)
        K = self.w_k(key).view(seq_len, batch_size, self.n_heads, self.d_k).permute(1, 2, 0, 3)
        V = self.w_v(value).view(seq_len, batch_size, self.n_heads, self.d_k).permute(1, 2, 0, 3)
        
        # 计算注意力
        attention_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 重塑并通过输出线性层
        # attention_output: [batch_size, n_heads, seq_len, d_k] -> [seq_len, batch_size, d_model]
        attention_output = attention_output.permute(2, 0, 1, 3).contiguous().view(
            seq_len, batch_size, d_model)
        
        return self.w_o(attention_output)
    
    def scaled_dot_product_attention(self, Q: torch.Tensor, K: torch.Tensor,
                                   V: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """缩放点积注意力"""
        # Q, K, V: [batch_size, n_heads, seq_len, d_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # 确保掩码维度匹配 [batch_size, n_heads, seq_len, seq_len]
            # scores的形状: [batch_size, n_heads, seq_len, seq_len]
            batch_size, n_heads, seq_len, _ = scores.size()

            # 调试信息
            # print(f"Debug - scores shape: {scores.shape}, mask shape: {mask.shape}")
            # print(f"Debug - batch_size: {batch_size}, n_heads: {n_heads}, seq_len: {seq_len}")

            if mask.dim() == 4:
                # 如果掩码是 [1, 1, seq_len, seq_len]，扩展到匹配批次大小和头数
                if mask.size(0) == 1 and mask.size(1) == 1:
                    mask = mask.expand(batch_size, n_heads, seq_len, seq_len)
            elif mask.dim() == 2:
                # 如果掩码是 [seq_len, seq_len]，扩展维度
                mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, n_heads, seq_len, seq_len)

            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        return torch.matmul(attention_weights, V)


class FeedForward(nn.Module):
    """前馈网络"""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class TransformerBlock(nn.Module):
    """Transformer块"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [seq_len, batch_size, d_model]
            mask: 注意力掩码
        Returns:
            Transformer块输出
        """
        # 自注意力 + 残差连接 + 层归一化
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


class SmallTransformerLM(nn.Module):
    """小型Transformer语言模型"""

    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 8,
                 n_layers: int = 6, d_ff: int = 1024, max_seq_len: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len  # 保存最大序列长度

        # 词嵌入层
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        # Transformer层
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # 输出层
        self.layer_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 权重共享（可选）
        self.lm_head.weight = self.token_embedding.weight

        self.dropout = nn.Dropout(dropout)

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """初始化模型权重"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def create_causal_mask(self, seq_len: int) -> torch.Tensor:
        """创建因果掩码（下三角矩阵）"""
        mask = torch.tril(torch.ones(seq_len, seq_len))
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.size()

        # 词嵌入
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = x.transpose(0, 1)  # [seq_len, batch_size, d_model]

        # 位置编码
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # 创建因果掩码
        causal_mask = self.create_causal_mask(seq_len).to(input_ids.device)

        # 通过Transformer层
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, causal_mask)

        # 层归一化
        x = self.layer_norm(x)

        # 转换回 [batch_size, seq_len, d_model]
        x = x.transpose(0, 1)

        # 输出层
        logits = self.lm_head(x)

        return logits

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50,
                temperature: float = 1.0, top_p: float = 0.9, do_sample: bool = True) -> torch.Tensor:
        """文本生成方法"""
        self.eval()

        with torch.no_grad():
            original_length = input_ids.size(1)
            tokens_generated = 0

            for _ in range(max_new_tokens):
                # 检查序列长度是否超过最大限制
                if input_ids.size(1) >= self.max_seq_len:
                    if tokens_generated == 0:
                        print(f"警告: 输入序列长度 {original_length} 已接近最大限制 {self.max_seq_len}")
                    else:
                        print(f"信息: 已生成 {tokens_generated} 个token，达到最大序列长度 {self.max_seq_len}")
                    break

                # 创建attention mask (所有位置都是1，因为生成时没有padding)
                attention_mask = torch.ones_like(input_ids)

                # 获取logits
                logits = self.forward(input_ids, attention_mask)
                next_token_logits = logits[:, -1, :] / temperature

                if do_sample:
                    # Top-p采样
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                        # 移除累积概率超过top_p的token
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0

                        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        next_token_logits[indices_to_remove] = -float('Inf')

                    # 采样
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    # 贪心解码
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                # 拼接新token
                input_ids = torch.cat([input_ids, next_token], dim=1)
                tokens_generated += 1

        return input_ids

    def get_num_params(self) -> int:
        """获取模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
