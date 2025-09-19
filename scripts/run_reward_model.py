#!/usr/bin/env python3
"""
运行奖励模型训练的脚本
"""

import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.training.reward_model_training import main

if __name__ == "__main__":
    print("开始运行奖励模型训练...")
    print("=" * 50)
    
    # 确保必要的目录存在
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("checkpoints/reward_model", exist_ok=True)
    os.makedirs("logs/reward_model", exist_ok=True)
    
    # 检查SFT模型是否存在
    sft_model_path = "checkpoints/sft/best_sft_model.pt"
    if not os.path.exists(sft_model_path):
        print(f"警告: SFT模型不存在: {sft_model_path}")
        print("请先运行SFT训练: python scripts/run_sft.py")
        print("或者将从随机初始化开始奖励模型训练")
        print()
    
    # 运行奖励模型训练
    main()
    
    print("=" * 50)
    print("奖励模型训练完成！")
