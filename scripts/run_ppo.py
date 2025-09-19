#!/usr/bin/env python3
"""
运行PPO训练的脚本
"""

import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.training.ppo import main

if __name__ == "__main__":
    print("开始运行PPO训练...")
    print("=" * 50)
    
    # 确保必要的目录存在
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("checkpoints/ppo", exist_ok=True)
    os.makedirs("logs/ppo", exist_ok=True)
    
    # 检查必要的模型是否存在
    sft_model_path = "checkpoints/sft/best_sft_model.pt"
    reward_model_path = "checkpoints/reward_model/best_reward_model.pt"
    
    missing_models = []
    if not os.path.exists(sft_model_path):
        missing_models.append(f"SFT模型: {sft_model_path}")
    
    if not os.path.exists(reward_model_path):
        missing_models.append(f"奖励模型: {reward_model_path}")
    
    if missing_models:
        print("警告: 以下模型文件不存在:")
        for model in missing_models:
            print(f"  - {model}")
        print("\n请确保已完成前面的训练步骤:")
        print("  1. 预训练: python scripts/run_pretrain.py")
        print("  2. SFT训练: python scripts/run_sft.py")
        print("  3. 奖励模型训练: python scripts/run_reward_model.py")
        print("\n或者PPO将从可用的模型开始训练")
        print()
    
    # 运行PPO训练
    main()
    
    print("=" * 50)
    print("PPO训练完成！")
