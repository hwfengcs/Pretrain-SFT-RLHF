#!/usr/bin/env python3
"""
完整训练流程自动化脚本
按顺序执行：数据生成 → 预训练 → SFT → 奖励模型 → PPO
"""

import os
import sys
import time
import subprocess
import argparse
from datetime import datetime

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


def run_command(command, description):
    """运行命令并处理错误"""
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"{'='*60}")
    print(f"执行命令: {command}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    
    try:
        # 运行命令
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=False, text=True)
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"✅ {description} 完成!")
        print(f"耗时: {duration:.1f} 秒")
        
        return True
        
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"❌ {description} 失败!")
        print(f"错误代码: {e.returncode}")
        print(f"耗时: {duration:.1f} 秒")
        
        return False


def check_dependencies():
    """检查依赖是否安装"""
    print("🔍 检查依赖...")
    
    try:
        import torch
        import yaml
        import numpy as np
        import matplotlib.pyplot as plt
        import tqdm
        print("✅ 所有依赖已安装")
        return True
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请运行: pip install -r requirements.txt")
        return False


def create_directories():
    """创建必要的目录"""
    print("📁 创建目录结构...")
    
    directories = [
        "data/raw",
        "data/processed", 
        "checkpoints/pretrain",
        "checkpoints/sft",
        "checkpoints/reward_model",
        "checkpoints/ppo",
        "logs/pretrain",
        "logs/sft", 
        "logs/reward_model",
        "logs/ppo",
        "evaluation_results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✅ 目录结构创建完成")


def main():
    parser = argparse.ArgumentParser(description="完整LLM训练流程")
    parser.add_argument("--skip_data_generation", action="store_true",
                       help="跳过数据生成步骤")
    parser.add_argument("--skip_pretrain", action="store_true",
                       help="跳过预训练步骤")
    parser.add_argument("--skip_sft", action="store_true", 
                       help="跳过SFT步骤")
    parser.add_argument("--skip_reward_model", action="store_true",
                       help="跳过奖励模型训练步骤")
    parser.add_argument("--skip_ppo", action="store_true",
                       help="跳过PPO训练步骤")
    parser.add_argument("--run_evaluation", action="store_true",
                       help="在训练完成后运行评估")
    
    args = parser.parse_args()
    
    print("🎯 小型LLM完整训练流程")
    print("="*60)
    
    # 记录开始时间
    pipeline_start_time = time.time()
    
    # 检查依赖
    if not check_dependencies():
        return
    
    # 创建目录
    create_directories()
    
    # 训练步骤
    steps = []
    
    if not args.skip_data_generation:
        steps.append(("python scripts/generate_data.py", "生成训练数据"))
    
    if not args.skip_pretrain:
        steps.append(("python scripts/run_pretrain.py", "预训练"))
    
    if not args.skip_sft:
        steps.append(("python scripts/run_sft.py", "监督微调(SFT)"))
    
    if not args.skip_reward_model:
        steps.append(("python scripts/run_reward_model.py", "奖励模型训练"))
    
    if not args.skip_ppo:
        steps.append(("python scripts/run_ppo.py", "PPO强化学习训练"))
    
    # 执行训练步骤
    success_count = 0
    total_steps = len(steps)
    
    for i, (command, description) in enumerate(steps, 1):
        print(f"\n📍 步骤 {i}/{total_steps}: {description}")
        
        if run_command(command, description):
            success_count += 1
        else:
            print(f"⚠️  步骤 {i} 失败，但继续执行后续步骤...")
    
    # 运行评估（如果请求）
    if args.run_evaluation:
        print(f"\n📍 额外步骤: 模型评估")
        
        # 评估不同阶段的模型
        evaluation_models = [
            ("checkpoints/pretrain/best_model.pt", "预训练模型"),
            ("checkpoints/sft/best_sft_model.pt", "SFT模型"),
        ]
        
        # 检查PPO模型
        ppo_dir = "checkpoints/ppo"
        if os.path.exists(ppo_dir):
            ppo_files = [f for f in os.listdir(ppo_dir) if f.endswith('.pt')]
            if ppo_files:
                # 选择最新的PPO模型
                latest_ppo = max(ppo_files, key=lambda x: os.path.getctime(os.path.join(ppo_dir, x)))
                evaluation_models.append((os.path.join(ppo_dir, latest_ppo), "PPO模型"))
        
        for model_path, model_name in evaluation_models:
            if os.path.exists(model_path):
                eval_command = f"python scripts/run_evaluation.py --model_path {model_path} --output_dir evaluation_results/{model_name.replace('模型', '')}"
                run_command(eval_command, f"评估{model_name}")
    
    # 总结
    pipeline_end_time = time.time()
    total_duration = pipeline_end_time - pipeline_start_time
    
    print(f"\n{'='*60}")
    print("🎉 训练流程完成!")
    print(f"{'='*60}")
    print(f"成功步骤: {success_count}/{total_steps}")
    print(f"总耗时: {total_duration/60:.1f} 分钟")
    
    # 显示生成的文件
    print(f"\n📂 生成的文件:")
    
    # 检查模型文件
    model_dirs = ["checkpoints/pretrain", "checkpoints/sft", "checkpoints/reward_model", "checkpoints/ppo"]
    for model_dir in model_dirs:
        if os.path.exists(model_dir):
            files = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
            if files:
                print(f"  {model_dir}:")
                for file in files[:3]:  # 只显示前3个文件
                    file_path = os.path.join(model_dir, file)
                    file_size = os.path.getsize(file_path) / (1024*1024)  # MB
                    print(f"    - {file} ({file_size:.1f} MB)")
                if len(files) > 3:
                    print(f"    ... 和其他 {len(files)-3} 个文件")
    
    # 使用说明
    print(f"\n🎮 使用说明:")
    print("1. 交互式对话:")
    print("   python src/evaluation/interactive_inference.py --model_path checkpoints/sft/best_sft_model.pt")
    print("\n2. 模型评估:")
    print("   python scripts/run_evaluation.py --model_path <模型路径>")
    print("\n3. 查看训练曲线:")
    print("   检查各个checkpoints目录下的PNG图片文件")
    
    if success_count == total_steps:
        print(f"\n🎊 恭喜！所有训练步骤都成功完成！")
    else:
        print(f"\n⚠️  有 {total_steps - success_count} 个步骤失败，请检查日志")


if __name__ == "__main__":
    main()
