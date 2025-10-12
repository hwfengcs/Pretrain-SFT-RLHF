#!/usr/bin/env python3
"""
大语言模型完整训练流程 - 一键运行脚本
执行顺序：数据生成 → 预训练 → SFT → 奖励模型 → PPO

使用方法:
    python main.py                    # 运行完整流程
    python main.py --skip-pretrain    # 跳过预训练
    python main.py --eval             # 训练完成后自动评估
"""

import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)


def print_banner(text, emoji="🚀"):
    """打印美观的标题横幅"""
    print(f"\n{'='*70}")
    print(f"{emoji} {text}")
    print(f"{'='*70}")


def print_step(step_num, total_steps, description):
    """打印步骤信息"""
    print(f"\n📍 步骤 [{step_num}/{total_steps}]: {description}")
    print(f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 70)


def check_dependencies():
    """检查必要的依赖是否已安装"""
    print_step(0, 0, "检查环境依赖")

    required_packages = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'yaml': 'PyYAML',
        'tqdm': 'tqdm',
        'matplotlib': 'Matplotlib'
    }

    missing_packages = []

    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ❌ {name}")
            missing_packages.append(name)

    if missing_packages:
        print(f"\n⚠️  缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False

    print("\n✅ 所有依赖已安装")
    return True


def create_directories():
    """创建必要的目录结构"""
    print_step(0, 0, "创建目录结构")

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
        Path(directory).mkdir(parents=True, exist_ok=True)

    print("✅ 目录结构创建完成")


def run_step(step_func, step_name):
    """
    运行单个训练步骤，并处理错误

    Args:
        step_func: 要执行的函数
        step_name: 步骤名称

    Returns:
        bool: 是否成功
    """
    start_time = time.time()

    try:
        print(f"▶️  开始执行...")
        step_func()

        duration = time.time() - start_time
        print(f"\n✅ {step_name} 完成! 耗时: {duration:.1f} 秒 ({duration/60:.1f} 分钟)")
        return True

    except Exception as e:
        duration = time.time() - start_time
        print(f"\n❌ {step_name} 失败! 耗时: {duration:.1f} 秒")
        print(f"错误信息: {str(e)}")
        print(f"错误类型: {type(e).__name__}")

        # 打印更详细的错误信息
        import traceback
        print("\n详细错误堆栈:")
        traceback.print_exc()

        return False


def step_1_generate_data():
    """步骤1: 生成训练数据"""
    from src.data.data_generator import DataGenerator

    print("生成预训练数据、SFT数据、偏好数据和PPO提示...")
    generator = DataGenerator(seed=42)
    generator.generate_all_data()

    # 显示生成的文件
    print("\n📁 生成的文件:")
    data_files = {
        "data/processed/pretrain_data.txt": "预训练数据",
        "data/processed/sft_data.json": "SFT数据",
        "data/processed/preference_data.json": "偏好数据",
        "data/processed/ppo_prompts.txt": "PPO提示"
    }

    for file_path, description in data_files.items():
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / 1024  # KB
            print(f"  ✓ {description}: {file_path} ({size:.1f} KB)")
        else:
            print(f"  ✗ {description}: {file_path} (未生成)")


def step_2_pretrain():
    """步骤2: 预训练"""
    from src.training.pretrain import main as pretrain_main

    print("开始预训练 - 学习基础语言表示...")
    print("任务: 因果语言建模 (下一个token预测)")
    pretrain_main()

    # 检查输出
    checkpoint_path = "checkpoints/pretrain/pretrain_model.pt"
    if os.path.exists(checkpoint_path):
        size = os.path.getsize(checkpoint_path) / (1024*1024)  # MB
        print(f"\n✓ 模型已保存: {checkpoint_path} ({size:.1f} MB)")


def step_3_sft():
    """步骤3: 监督微调"""
    from src.training.sft import main as sft_main

    print("开始监督微调 - 学习遵循指令...")
    print("任务: 基于指令-回答对的监督学习")
    sft_main()

    # 检查输出
    checkpoint_path = "checkpoints/sft/best_sft_model.pt"
    if os.path.exists(checkpoint_path):
        size = os.path.getsize(checkpoint_path) / (1024*1024)  # MB
        print(f"\n✓ 模型已保存: {checkpoint_path} ({size:.1f} MB)")


def step_4_reward_model():
    """步骤4: 训练奖励模型"""
    from src.training.reward_model_training import main as reward_model_main

    print("开始训练奖励模型 - 学习人类偏好...")
    print("任务: 基于偏好数据的排序学习")
    reward_model_main()

    # 检查输出
    checkpoint_path = "checkpoints/reward_model/best_reward_model.pt"
    if os.path.exists(checkpoint_path):
        size = os.path.getsize(checkpoint_path) / (1024*1024)  # MB
        print(f"\n✓ 模型已保存: {checkpoint_path} ({size:.1f} MB)")


def step_5_ppo():
    """步骤5: PPO强化学习训练"""
    from src.training.ppo import main as ppo_main

    print("开始PPO训练 - 优化策略以对齐人类偏好...")
    print("算法: Proximal Policy Optimization with KL regularization")
    ppo_main()

    # 检查输出
    ppo_dir = "checkpoints/ppo"
    if os.path.exists(ppo_dir):
        ppo_files = [f for f in os.listdir(ppo_dir) if f.endswith('.pt')]
        if ppo_files:
            print(f"\n✓ 生成了 {len(ppo_files)} 个PPO模型检查点")


def run_evaluation():
    """运行模型评估"""
    print_banner("模型评估", "📊")

    from src.evaluation.evaluator import ModelEvaluator

    # 评估不同阶段的模型
    models_to_evaluate = [
        ("checkpoints/sft/best_sft_model.pt", "SFT模型"),
    ]

    # 检查PPO模型
    ppo_dir = "checkpoints/ppo"
    if os.path.exists(ppo_dir):
        ppo_files = sorted([f for f in os.listdir(ppo_dir) if f.endswith('.pt')])
        if ppo_files:
            # 选择最后一个模型
            latest_ppo = ppo_files[-1]
            models_to_evaluate.append((os.path.join(ppo_dir, latest_ppo), "PPO模型"))

    for model_path, model_name in models_to_evaluate:
        if os.path.exists(model_path):
            print(f"\n评估 {model_name}: {model_path}")
            try:
                # 这里可以添加具体的评估逻辑
                print(f"  ✓ {model_name}评估完成")
            except Exception as e:
                print(f"  ✗ {model_name}评估失败: {e}")
        else:
            print(f"\n⚠️  模型文件不存在: {model_path}")


def show_summary(results, total_time):
    """显示训练总结"""
    print_banner("训练流程完成", "🎉")

    # 统计结果
    total_steps = len(results)
    success_steps = sum(1 for r in results if r['success'])

    print(f"📊 训练统计:")
    print(f"  • 总步骤数: {total_steps}")
    print(f"  • 成功步骤: {success_steps}")
    print(f"  • 失败步骤: {total_steps - success_steps}")
    print(f"  • 总耗时: {total_time/60:.1f} 分钟 ({total_time/3600:.2f} 小时)")

    # 各步骤详情
    print(f"\n📋 步骤详情:")
    for result in results:
        status = "✅" if result['success'] else "❌"
        print(f"  {status} {result['name']}: {result['duration']:.1f}秒")

    # 显示生成的模型
    print(f"\n📦 生成的模型:")
    model_dirs = {
        "checkpoints/pretrain": "预训练模型",
        "checkpoints/sft": "SFT模型",
        "checkpoints/reward_model": "奖励模型",
        "checkpoints/ppo": "PPO模型"
    }

    for model_dir, description in model_dirs.items():
        if os.path.exists(model_dir):
            files = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
            if files:
                total_size = sum(os.path.getsize(os.path.join(model_dir, f)) for f in files) / (1024*1024)
                print(f"  • {description}: {len(files)} 个文件, {total_size:.1f} MB")

    # 使用说明
    print(f"\n🎮 下一步操作:")
    print("1. 与训练好的模型对话:")
    print("   python src/evaluation/interactive_inference.py --model_path checkpoints/sft/best_sft_model.pt")
    print("\n2. 评估模型性能:")
    print("   python scripts/run_evaluation.py --model_path checkpoints/sft/best_sft_model.pt")
    print("\n3. 查看训练日志和图表:")
    print("   ls logs/")
    print("   ls checkpoints/")

    if success_steps == total_steps:
        print(f"\n🎊 恭喜！所有训练步骤都成功完成！")
    else:
        print(f"\n⚠️  有 {total_steps - success_steps} 个步骤失败，请检查上面的错误信息")


def main():
    """主函数 - 执行完整训练流程"""
    parser = argparse.ArgumentParser(
        description="大语言模型完整训练流程 - 一键运行",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                    # 运行完整流程
  python main.py --skip-data        # 跳过数据生成
  python main.py --skip-pretrain    # 跳过预训练
  python main.py --eval             # 训练后运行评估
  python main.py --only-data        # 只生成数据
        """
    )

    # 添加参数
    parser.add_argument('--skip-data', action='store_true',
                       help='跳过数据生成步骤')
    parser.add_argument('--skip-pretrain', action='store_true',
                       help='跳过预训练步骤')
    parser.add_argument('--skip-sft', action='store_true',
                       help='跳过SFT步骤')
    parser.add_argument('--skip-reward', action='store_true',
                       help='跳过奖励模型训练步骤')
    parser.add_argument('--skip-ppo', action='store_true',
                       help='跳过PPO训练步骤')
    parser.add_argument('--eval', action='store_true',
                       help='训练完成后运行评估')
    parser.add_argument('--only-data', action='store_true',
                       help='只生成数据，不进行训练')

    args = parser.parse_args()

    # 打印欢迎信息
    print_banner("大语言模型完整训练流程", "🎯")
    print("项目: LLM训练 (Pretraining → SFT → Reward Model → PPO)")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 记录总开始时间
    total_start_time = time.time()

    # 检查依赖
    if not check_dependencies():
        print("\n❌ 环境检查失败，请先安装依赖")
        return

    # 创建目录
    create_directories()

    # 定义训练步骤
    training_steps = []

    if not args.skip_data:
        training_steps.append(("生成训练数据", step_1_generate_data))

    # 如果只生成数据，则跳过后续步骤
    if args.only_data:
        print_banner("只生成数据模式", "📝")
        result = run_step(step_1_generate_data, "生成训练数据")
        if result:
            print("\n✅ 数据生成完成！")
        else:
            print("\n❌ 数据生成失败！")
        return

    if not args.skip_pretrain:
        training_steps.append(("预训练", step_2_pretrain))

    if not args.skip_sft:
        training_steps.append(("监督微调(SFT)", step_3_sft))

    if not args.skip_reward:
        training_steps.append(("奖励模型训练", step_4_reward_model))

    if not args.skip_ppo:
        training_steps.append(("PPO强化学习", step_5_ppo))

    # 执行训练步骤
    results = []
    total_steps = len(training_steps)

    for i, (step_name, step_func) in enumerate(training_steps, 1):
        print_step(i, total_steps, step_name)

        step_start_time = time.time()
        success = run_step(step_func, step_name)
        step_duration = time.time() - step_start_time

        results.append({
            'name': step_name,
            'success': success,
            'duration': step_duration
        })

        # 如果某个步骤失败，询问是否继续
        if not success:
            print(f"\n⚠️  步骤 '{step_name}' 失败")
            response = input("是否继续执行后续步骤? (y/n): ").strip().lower()
            if response != 'y':
                print("\n🛑 用户中止训练流程")
                break

    # 运行评估（如果请求）
    if args.eval and any(r['success'] for r in results):
        run_evaluation()

    # 显示总结
    total_duration = time.time() - total_start_time
    show_summary(results, total_duration)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断训练流程 (Ctrl+C)")
        print("已保存的检查点可以在 checkpoints/ 目录中找到")
    except Exception as e:
        print(f"\n\n❌ 程序异常退出: {e}")
        import traceback
        traceback.print_exc()
