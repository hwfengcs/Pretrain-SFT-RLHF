"""
交互式推理脚本
提供命令行界面与训练好的模型进行对话
"""

import torch
import argparse
import os
import sys
from typing import Optional

# 添加项目根目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.evaluation.evaluator import load_model_for_evaluation
from src.models.transformer import SmallTransformerLM
from src.data.tokenizer import SimpleTokenizer


class InteractiveInference:
    """交互式推理类"""
    
    def __init__(self, model_path: str, config_path: str = "configs/model_config.yaml",
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            model_path: 模型路径
            config_path: 配置文件路径
            device: 设备
        """
        self.device = device
        print(f"加载模型: {model_path}")
        print(f"使用设备: {device}")
        
        # 加载模型和tokenizer
        self.model, self.tokenizer = load_model_for_evaluation(
            model_path, config_path, device
        )
        
        print("模型加载完成!")
        print(f"词汇表大小: {len(self.tokenizer.vocab)}")
        
        # 生成参数
        self.generation_config = {
            'max_new_tokens': 100,
            'temperature': 0.8,
            'top_p': 0.9,
            'do_sample': True
        }
    
    def generate_response(self, prompt: str) -> str:
        """
        生成回答
        Args:
            prompt: 输入提示
        Returns:
            生成的回答
        """
        self.model.eval()
        
        # 编码输入
        input_ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=True)], 
                               dtype=torch.long).to(self.device)
        
        # 生成回答
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids,
                max_new_tokens=self.generation_config['max_new_tokens'],
                temperature=self.generation_config['temperature'],
                top_p=self.generation_config['top_p'],
                do_sample=self.generation_config['do_sample']
            )
        
        # 解码生成的文本
        generated_text = self.tokenizer.decode(generated_ids[0].tolist())
        
        # 提取回答部分
        if prompt in generated_text:
            response = generated_text.split(prompt, 1)[-1].strip()
        else:
            response = generated_text
        
        return response
    
    def update_generation_config(self, **kwargs):
        """更新生成配置"""
        for key, value in kwargs.items():
            if key in self.generation_config:
                self.generation_config[key] = value
                print(f"已更新 {key} = {value}")
            else:
                print(f"未知参数: {key}")
    
    def show_generation_config(self):
        """显示当前生成配置"""
        print("当前生成配置:")
        for key, value in self.generation_config.items():
            print(f"  {key}: {value}")
    
    def interactive_chat(self):
        """开始交互式对话"""
        print("\n" + "="*50)
        print("🤖 小型LLM交互式对话系统")
        print("="*50)
        print("输入 'quit' 或 'exit' 退出")
        print("输入 'config' 查看生成配置")
        print("输入 'set <参数名> <值>' 修改生成参数")
        print("例如: set temperature 0.5")
        print("-"*50)
        
        while True:
            try:
                # 获取用户输入
                user_input = input("\n👤 您: ").strip()
                
                if not user_input:
                    continue
                
                # 处理特殊命令
                if user_input.lower() in ['quit', 'exit', '退出']:
                    print("👋 再见!")
                    break
                
                elif user_input.lower() == 'config':
                    self.show_generation_config()
                    continue
                
                elif user_input.lower().startswith('set '):
                    parts = user_input.split()
                    if len(parts) == 3:
                        param_name = parts[1]
                        try:
                            param_value = float(parts[2]) if '.' in parts[2] else int(parts[2])
                            self.update_generation_config(**{param_name: param_value})
                        except ValueError:
                            self.update_generation_config(**{param_name: parts[2]})
                    else:
                        print("格式错误，请使用: set <参数名> <值>")
                    continue
                
                # 生成回答
                print("🤖 正在思考...")
                response = self.generate_response(user_input)
                print(f"🤖 助手: {response}")
                
            except KeyboardInterrupt:
                print("\n👋 再见!")
                break
            except Exception as e:
                print(f"❌ 发生错误: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="交互式推理脚本")
    parser.add_argument("--model_path", type=str, required=True,
                       help="模型文件路径")
    parser.add_argument("--config_path", type=str, default="configs/model_config.yaml",
                       help="配置文件路径")
    parser.add_argument("--device", type=str, default="auto",
                       help="设备 (cpu/cuda/auto)")
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == "auto":
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        print(f"❌ 模型文件不存在: {args.model_path}")
        print("\n可用的模型文件:")
        
        # 列出可能的模型文件
        model_dirs = [
            "checkpoints/pretrain",
            "checkpoints/sft", 
            "checkpoints/ppo"
        ]
        
        for model_dir in model_dirs:
            if os.path.exists(model_dir):
                files = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
                if files:
                    print(f"  {model_dir}:")
                    for file in files:
                        print(f"    - {os.path.join(model_dir, file)}")
        
        return
    
    # 创建交互式推理实例
    inference = InteractiveInference(
        model_path=args.model_path,
        config_path=args.config_path,
        device=device
    )
    
    # 开始交互式对话
    inference.interactive_chat()


if __name__ == "__main__":
    main()
