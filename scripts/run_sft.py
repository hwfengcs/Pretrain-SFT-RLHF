#!/usr/bin/env python3
"""
运行监督微调(SFT)的脚本
"""

import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.training.sft import main

if __name__ == "__main__":
    print("开始运行监督微调(SFT)...")
    print("=" * 50)
    
    # 确保必要的目录存在
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("checkpoints/sft", exist_ok=True)
    os.makedirs("logs/sft", exist_ok=True)
    
    # 检查预训练模型是否存在
    pretrain_model_path = "checkpoints/pretrain/best_model.pt"
    if not os.path.exists(pretrain_model_path):
        print(f"警告: 预训练模型不存在: {pretrain_model_path}")
        print("请先运行预训练: python scripts/run_pretrain.py")
        print("或者将从随机初始化开始SFT训练")
        print()
    
    # 运行SFT
    main()
    
    print("=" * 50)
    print("监督微调(SFT)完成！")
