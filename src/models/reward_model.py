"""
奖励模型实现
用于RLHF阶段的人类偏好学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .transformer import SmallTransformerLM


class RewardModel(nn.Module):
    """
    奖励模型，基于预训练的语言模型
    用于学习人类偏好，输出标量奖励分数
    """
    
    def __init__(self, base_model: SmallTransformerLM, dropout: float = 0.1):
        super().__init__()
        self.base_model = base_model
        self.d_model = base_model.d_model
        
        # 移除语言模型头，添加奖励头
        self.reward_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model // 2, 1)  # 输出标量奖励
        )
        
        # 冻结部分基础模型参数（可选）
        self.freeze_base_model = False
        
    def freeze_base_parameters(self):
        """冻结基础模型参数，只训练奖励头"""
        self.freeze_base_model = True
        for param in self.base_model.parameters():
            param.requires_grad = False
    
    def unfreeze_base_parameters(self):
        """解冻基础模型参数"""
        self.freeze_base_model = False
        for param in self.base_model.parameters():
            param.requires_grad = True
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
        Returns:
            rewards: [batch_size, 1] 标量奖励分数
        """
        batch_size, seq_len = input_ids.size()
        
        # 通过基础模型获取隐藏状态
        # 我们需要修改base_model的forward方法来返回隐藏状态
        x = self.base_model.token_embedding(input_ids) * (self.d_model ** 0.5)
        x = x.transpose(0, 1)  # [seq_len, batch_size, d_model]
        
        # 位置编码
        x = self.base_model.pos_encoding(x)
        x = self.base_model.dropout(x)
        
        # 创建因果掩码
        causal_mask = self.base_model.create_causal_mask(seq_len).to(input_ids.device)
        
        # 通过Transformer层
        for transformer_block in self.base_model.transformer_blocks:
            x = transformer_block(x, causal_mask)
        
        # 层归一化
        x = self.base_model.layer_norm(x)
        
        # 转换回 [batch_size, seq_len, d_model]
        x = x.transpose(0, 1)
        
        # 使用最后一个token的表示（或者可以使用平均池化）
        if attention_mask is not None:
            # 找到每个序列的最后一个有效token
            last_token_indices = attention_mask.sum(dim=1) - 1
            last_hidden_states = x[torch.arange(batch_size), last_token_indices]
        else:
            # 使用最后一个token
            last_hidden_states = x[:, -1, :]
        
        # 通过奖励头获得奖励分数
        rewards = self.reward_head(last_hidden_states)
        
        return rewards
    
    def compute_ranking_loss(self, chosen_rewards: torch.Tensor, 
                           rejected_rewards: torch.Tensor) -> torch.Tensor:
        """
        计算排序损失（Bradley-Terry模型）
        Args:
            chosen_rewards: [batch_size, 1] 选择回答的奖励
            rejected_rewards: [batch_size, 1] 拒绝回答的奖励
        Returns:
            loss: 排序损失
        """
        # Bradley-Terry损失：-log(sigmoid(chosen - rejected))
        diff = chosen_rewards - rejected_rewards
        loss = -F.logsigmoid(diff).mean()
        return loss
    
    def compute_accuracy(self, chosen_rewards: torch.Tensor, 
                        rejected_rewards: torch.Tensor) -> float:
        """
        计算排序准确率
        Args:
            chosen_rewards: [batch_size, 1] 选择回答的奖励
            rejected_rewards: [batch_size, 1] 拒绝回答的奖励
        Returns:
            accuracy: 准确率
        """
        correct = (chosen_rewards > rejected_rewards).float()
        return correct.mean().item()


class RewardModelTrainer:
    """奖励模型训练器"""
    
    def __init__(self, model: RewardModel, optimizer: torch.optim.Optimizer, 
                 device: torch.device):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        
    def train_step(self, chosen_input_ids: torch.Tensor, chosen_attention_mask: torch.Tensor,
                   rejected_input_ids: torch.Tensor, rejected_attention_mask: torch.Tensor) -> Tuple[float, float]:
        """
        单步训练
        Args:
            chosen_input_ids: 选择回答的input_ids
            chosen_attention_mask: 选择回答的attention_mask
            rejected_input_ids: 拒绝回答的input_ids
            rejected_attention_mask: 拒绝回答的attention_mask
        Returns:
            loss, accuracy
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # 前向传播
        chosen_rewards = self.model(chosen_input_ids, chosen_attention_mask)
        rejected_rewards = self.model(rejected_input_ids, rejected_attention_mask)
        
        # 计算损失
        loss = self.model.compute_ranking_loss(chosen_rewards, rejected_rewards)
        
        # 反向传播
        loss.backward()
        self.optimizer.step()
        
        # 计算准确率
        accuracy = self.model.compute_accuracy(chosen_rewards, rejected_rewards)
        
        return loss.item(), accuracy
    
    def evaluate_step(self, chosen_input_ids: torch.Tensor, chosen_attention_mask: torch.Tensor,
                     rejected_input_ids: torch.Tensor, rejected_attention_mask: torch.Tensor) -> Tuple[float, float]:
        """
        单步评估
        """
        self.model.eval()
        
        with torch.no_grad():
            chosen_rewards = self.model(chosen_input_ids, chosen_attention_mask)
            rejected_rewards = self.model(rejected_input_ids, rejected_attention_mask)
            
            loss = self.model.compute_ranking_loss(chosen_rewards, rejected_rewards)
            accuracy = self.model.compute_accuracy(chosen_rewards, rejected_rewards)
        
        return loss.item(), accuracy
