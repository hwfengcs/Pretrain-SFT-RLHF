#!/usr/bin/env python3
"""
生成所有训练数据的脚本
"""

import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.data.data_generator import DataGenerator

def main():
    print("开始生成训练数据...")
    print("=" * 50)
    
    # 确保目录存在
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    # 创建数据生成器
    generator = DataGenerator(seed=42)
    
    # 生成所有数据
    generator.generate_all_data()
    
    print("=" * 50)
    print("所有训练数据生成完成！")
    
    # 显示生成的文件
    print("\n生成的文件:")
    data_files = [
        "data/processed/pretrain_data.txt",
        "data/processed/sft_data.json", 
        "data/processed/preference_data.json",
        "data/processed/ppo_prompts.txt"
    ]
    
    for file_path in data_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"  ✓ {file_path} ({size:,} bytes)")
        else:
            print(f"  ✗ {file_path} (未找到)")

if __name__ == "__main__":
    main()
