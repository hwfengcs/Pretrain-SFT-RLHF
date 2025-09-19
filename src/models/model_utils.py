"""
模型工具函数
包含模型创建、加载、保存等实用功能
"""

import torch
import torch.nn as nn
import yaml
import os
from typing import Dict, Any, Optional
from .transformer import SmallTransformerLM
from .reward_model import RewardModel


def create_model_from_config(config_path: str) -> SmallTransformerLM:
    """
    从配置文件创建模型
    Args:
        config_path: 配置文件路径
    Returns:
        创建的模型实例
    """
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
    
    return model


def save_model(model: nn.Module, save_path: str, optimizer: Optional[torch.optim.Optimizer] = None,
               scheduler: Optional[Any] = None, epoch: int = 0, step: int = 0, 
               loss: float = 0.0, additional_info: Optional[Dict] = None):
    """
    保存模型检查点
    Args:
        model: 要保存的模型
        save_path: 保存路径
        optimizer: 优化器（可选）
        scheduler: 学习率调度器（可选）
        epoch: 当前epoch
        step: 当前step
        loss: 当前损失
        additional_info: 额外信息
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'epoch': epoch,
        'step': step,
        'loss': loss,
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if additional_info is not None:
        checkpoint.update(additional_info)
    
    torch.save(checkpoint, save_path)
    print(f"模型已保存到: {save_path}")


def load_model(model: nn.Module, load_path: str, optimizer: Optional[torch.optim.Optimizer] = None,
               scheduler: Optional[Any] = None, device: torch.device = torch.device('cpu')) -> Dict:
    """
    加载模型检查点
    Args:
        model: 要加载的模型
        load_path: 检查点路径
        optimizer: 优化器（可选）
        scheduler: 学习率调度器（可选）
        device: 设备
    Returns:
        包含epoch、step、loss等信息的字典
    """
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"检查点文件不存在: {load_path}")
    
    checkpoint = torch.load(load_path, map_location=device)
    
    # 加载模型状态
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # 加载调度器状态
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    info = {
        'epoch': checkpoint.get('epoch', 0),
        'step': checkpoint.get('step', 0),
        'loss': checkpoint.get('loss', 0.0)
    }
    
    print(f"模型已从 {load_path} 加载")
    print(f"Epoch: {info['epoch']}, Step: {info['step']}, Loss: {info['loss']:.4f}")
    
    return info


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    统计模型参数数量
    Args:
        model: 模型
    Returns:
        参数统计信息
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }


def print_model_info(model: nn.Module, model_name: str = "Model"):
    """
    打印模型信息
    Args:
        model: 模型
        model_name: 模型名称
    """
    param_info = count_parameters(model)
    
    print(f"\n=== {model_name} 信息 ===")
    print(f"总参数数量: {param_info['total_parameters']:,}")
    print(f"可训练参数: {param_info['trainable_parameters']:,}")
    print(f"不可训练参数: {param_info['non_trainable_parameters']:,}")
    print(f"模型大小: {param_info['total_parameters'] * 4 / 1024 / 1024:.2f} MB (假设float32)")
    
    # 打印模型结构概览
    print(f"\n模型结构:")
    for name, module in model.named_children():
        if hasattr(module, '__len__'):
            print(f"  {name}: {len(module)} layers")
        else:
            print(f"  {name}: {type(module).__name__}")


def create_reward_model_from_base(base_model_path: str, config_path: str) -> RewardModel:
    """
    从基础语言模型创建奖励模型
    Args:
        base_model_path: 基础模型检查点路径
        config_path: 配置文件路径
    Returns:
        奖励模型实例
    """
    # 创建基础模型
    base_model = create_model_from_config(config_path)
    
    # 加载预训练权重
    if os.path.exists(base_model_path):
        checkpoint = torch.load(base_model_path, map_location='cpu')
        base_model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载基础模型权重: {base_model_path}")
    
    # 创建奖励模型
    reward_model = RewardModel(base_model)
    
    return reward_model


def get_model_device(model: nn.Module) -> torch.device:
    """
    获取模型所在设备
    Args:
        model: 模型
    Returns:
        设备
    """
    return next(model.parameters()).device


def move_model_to_device(model: nn.Module, device: torch.device) -> nn.Module:
    """
    将模型移动到指定设备
    Args:
        model: 模型
        device: 目标设备
    Returns:
        移动后的模型
    """
    model = model.to(device)
    print(f"模型已移动到设备: {device}")
    return model
