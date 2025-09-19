#!/usr/bin/env python3
"""
运行预训练的脚本
"""

import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.training.pretrain import main

if __name__ == "__main__":
    print("开始运行预训练...")
    print("=" * 50)
    
    # 确保必要的目录存在
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("checkpoints/pretrain", exist_ok=True)
    os.makedirs("logs/pretrain", exist_ok=True)
    
    # 运行预训练
    main()
    
    print("=" * 50)
    print("预训练完成！")
