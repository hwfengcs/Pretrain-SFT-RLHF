#!/usr/bin/env python3
"""
运行模型评估的脚本
"""

import os
import sys
import argparse

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.evaluation.evaluator import ModelEvaluator, load_model_for_evaluation
import torch

def main():
    parser = argparse.ArgumentParser(description="模型评估脚本")
    parser.add_argument("--model_path", type=str, required=True,
                       help="模型文件路径")
    parser.add_argument("--config_path", type=str, default="configs/model_config.yaml",
                       help="配置文件路径")
    parser.add_argument("--device", type=str, default="auto",
                       help="设备 (cpu/cuda/auto)")
    parser.add_argument("--output_dir", type=str, default="evaluation_results",
                       help="评估结果输出目录")
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == "auto":
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"使用设备: {device}")
    
    # 加载模型
    model, tokenizer = load_model_for_evaluation(args.model_path, args.config_path, device)
    
    # 创建评估器
    evaluator = ModelEvaluator(model, tokenizer, device)
    
    # 准备测试数据
    test_data = {
        'perplexity_texts': [
            "今天天气很好，我感到很开心。",
            "学习是一件有趣的事情。",
            "在公园里，我看到了美丽的花朵。",
            "读书可以让人增长知识。",
            "音乐让我感到放松。"
        ],
        'generation_prompts': [
            "请解释什么是",
            "如何学习",
            "为什么",
            "请给我一些建议",
            "请描述"
        ],
        'instruction_data': [
            {
                'instruction': '请解释什么是学习？',
                'expected_response': '学习是获取知识和技能的过程。'
            },
            {
                'instruction': '如何保持健康？',
                'expected_response': '保持健康需要合理饮食、适量运动和充足睡眠。'
            },
            {
                'instruction': '为什么读书很重要？',
                'expected_response': '读书可以增长知识、开阔视野、提高思维能力。'
            }
        ]
    }
    
    # 生成评估报告
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "evaluation_report.json")
    
    print("开始模型评估...")
    report = evaluator.generate_evaluation_report(test_data, report_path)
    
    # 打印评估结果
    print("\n" + "="*50)
    print("📊 评估结果摘要")
    print("="*50)
    
    if 'perplexity' in report['evaluations']:
        print(f"困惑度: {report['evaluations']['perplexity']:.2f}")
    
    if 'generation_quality' in report['evaluations']:
        gen_quality = report['evaluations']['generation_quality']
        print(f"平均生成长度: {gen_quality['avg_length']:.1f}")
        print(f"多样性比率: {gen_quality['diversity_ratio']:.3f}")
    
    if 'instruction_following' in report['evaluations']:
        inst_following = report['evaluations']['instruction_following']
        print(f"指令跟随平均分: {inst_following['avg_score']:.3f}")
    
    print(f"\n详细报告已保存到: {report_path}")

if __name__ == "__main__":
    main()
