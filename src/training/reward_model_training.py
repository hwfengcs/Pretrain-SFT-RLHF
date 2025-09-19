"""
奖励模型训练脚本
实现基于人类偏好的奖励模型训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import yaml
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

# 导入自定义模块
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.transformer import SmallTransformerLM
from src.models.reward_model import RewardModel, RewardModelTrainer
from src.models.model_utils import save_model, load_model, print_model_info, create_model_from_config
from src.data.tokenizer import SimpleTokenizer, load_tokenizer
from src.data.datasets import PreferenceDataset, create_dataloader, load_json_data
from src.data.data_generator import DataGenerator


class RewardModelTrainingManager:
    """奖励模型训练管理器"""
    
    def __init__(self, config_path: str, base_model_path: str, 
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            config_path: 配置文件路径
            base_model_path: 基础模型路径（SFT模型）
            device: 训练设备
        """
        self.device = device
        self.config = self._load_config(config_path)
        self.base_model_path = base_model_path
        
        # 初始化组件
        self.reward_model = None
        self.tokenizer = None
        self.trainer = None
        self.train_loader = None
        self.val_loader = None
        
        # 训练状态
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        print(f"奖励模型训练管理器初始化完成，使用设备: {device}")
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def prepare_data(self):
        """准备训练数据"""
        print("准备奖励模型训练数据...")
        
        # 检查数据是否存在，不存在则生成
        data_path = self.config['rlhf']['reward_model']['data_path']
        if not os.path.exists(data_path):
            print("偏好数据不存在，正在生成...")
            generator = DataGenerator()
            generator.generate_preference_data(num_samples=400, save_path=data_path)
        
        # 加载JSON数据
        data = load_json_data(data_path)
        
        # 加载tokenizer
        tokenizer_path = "data/processed/tokenizer.pkl"
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer文件不存在: {tokenizer_path}。请先运行预训练。")
        
        self.tokenizer = load_tokenizer(tokenizer_path)
        
        # 创建数据集
        dataset = PreferenceDataset(
            data=data,
            tokenizer=self.tokenizer,
            max_length=512
        )
        
        # 分割训练集和验证集
        train_size = int(self.config['rlhf']['reward_model']['train_split'] * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        # 创建数据加载器
        self.train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['rlhf']['reward_model']['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        self.val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['rlhf']['reward_model']['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(val_dataset)}")
    
    def prepare_model(self):
        """准备奖励模型"""
        print("准备奖励模型...")
        
        # 从配置文件加载模型配置
        model_config_path = "configs/model_config.yaml"
        with open(model_config_path, 'r', encoding='utf-8') as f:
            model_config = yaml.safe_load(f)['model']
        
        # 创建基础语言模型
        base_model = SmallTransformerLM(
            vocab_size=model_config['vocab_size'],
            d_model=model_config['d_model'],
            n_heads=model_config['n_heads'],
            n_layers=model_config['n_layers'],
            d_ff=model_config['d_ff'],
            max_seq_len=model_config['max_seq_len'],
            dropout=model_config['dropout']
        )
        
        # 加载SFT模型权重
        if os.path.exists(self.base_model_path):
            print(f"加载SFT模型权重: {self.base_model_path}")
            checkpoint = torch.load(self.base_model_path, map_location=self.device)
            base_model.load_state_dict(checkpoint['model_state_dict'])
            print("SFT权重加载成功!")
        else:
            print(f"警告: SFT模型文件不存在: {self.base_model_path}")
            print("将从随机初始化开始训练奖励模型")
        
        # 创建奖励模型
        self.reward_model = RewardModel(base_model)
        self.reward_model = self.reward_model.to(self.device)
        
        # 可选：冻结基础模型的部分参数
        # self.reward_model.freeze_base_parameters()
        
        # 打印模型信息
        print_model_info(self.reward_model, "奖励模型")
        
        # 创建优化器
        optimizer = optim.AdamW(
            self.reward_model.parameters(),
            lr=self.config['rlhf']['reward_model']['learning_rate'],
            weight_decay=0.01
        )
        
        # 创建训练器
        self.trainer = RewardModelTrainer(
            model=self.reward_model,
            optimizer=optimizer,
            device=self.device
        )
    
    def train_epoch(self) -> Tuple[float, float]:
        """训练一个epoch"""
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Reward Epoch {self.current_epoch + 1}")
        
        for batch in progress_bar:
            # 将数据移动到设备
            chosen_input_ids = batch['chosen_input_ids'].to(self.device)
            chosen_attention_mask = batch['chosen_attention_mask'].to(self.device)
            rejected_input_ids = batch['rejected_input_ids'].to(self.device)
            rejected_attention_mask = batch['rejected_attention_mask'].to(self.device)

            # 训练一步
            loss, accuracy = self.trainer.train_step(
                chosen_input_ids=chosen_input_ids,
                chosen_attention_mask=chosen_attention_mask,
                rejected_input_ids=rejected_input_ids,
                rejected_attention_mask=rejected_attention_mask
            )
            
            total_loss += loss
            total_accuracy += accuracy
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss:.4f}',
                'acc': f'{accuracy:.4f}',
                'avg_loss': f'{total_loss / (progress_bar.n + 1):.4f}',
                'avg_acc': f'{total_accuracy / (progress_bar.n + 1):.4f}'
            })
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def validate(self) -> Tuple[float, float]:
        """验证模型"""
        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = len(self.val_loader)
        
        for batch in tqdm(self.val_loader, desc="Reward Validating"):
            # 将数据移动到设备
            chosen_input_ids = batch['chosen_input_ids'].to(self.device)
            chosen_attention_mask = batch['chosen_attention_mask'].to(self.device)
            rejected_input_ids = batch['rejected_input_ids'].to(self.device)
            rejected_attention_mask = batch['rejected_attention_mask'].to(self.device)

            # 验证一步
            loss, accuracy = self.trainer.evaluate_step(
                chosen_input_ids=chosen_input_ids,
                chosen_attention_mask=chosen_attention_mask,
                rejected_input_ids=rejected_input_ids,
                rejected_attention_mask=rejected_attention_mask
            )
            
            total_loss += loss
            total_accuracy += accuracy
        
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        
        return avg_loss, avg_accuracy
    
    def save_checkpoint(self, is_best: bool = False):
        """保存检查点"""
        output_dir = self.config['rlhf']['reward_model']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存当前检查点
        checkpoint_path = os.path.join(output_dir, f"reward_model_epoch_{self.current_epoch}.pt")
        save_model(
            model=self.reward_model,
            save_path=checkpoint_path,
            optimizer=self.trainer.optimizer,
            epoch=self.current_epoch,
            loss=self.train_losses[-1] if self.train_losses else 0.0,
            additional_info={
                'config': self.config,
                'tokenizer_vocab_size': len(self.tokenizer.vocab),
                'training_stage': 'reward_model',
                'accuracy': self.train_accuracies[-1] if self.train_accuracies else 0.0
            }
        )
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(output_dir, "best_reward_model.pt")
            save_model(
                model=self.reward_model,
                save_path=best_path,
                optimizer=self.trainer.optimizer,
                epoch=self.current_epoch,
                loss=self.val_losses[-1] if self.val_losses else 0.0,
                additional_info={
                    'config': self.config,
                    'tokenizer_vocab_size': len(self.tokenizer.vocab),
                    'training_stage': 'reward_model',
                    'accuracy': self.val_accuracies[-1] if self.val_accuracies else 0.0
                }
            )

    def train(self):
        """开始奖励模型训练"""
        print("开始奖励模型训练...")
        print(f"训练配置:")
        print(f"  - Epochs: {self.config['rlhf']['reward_model']['epochs']}")
        print(f"  - Batch size: {self.config['rlhf']['reward_model']['batch_size']}")
        print(f"  - Learning rate: {self.config['rlhf']['reward_model']['learning_rate']}")
        print(f"  - 设备: {self.device}")

        for epoch in range(self.config['rlhf']['reward_model']['epochs']):
            self.current_epoch = epoch

            # 训练一个epoch
            train_loss, train_accuracy = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_accuracy)

            # 验证
            val_loss, val_accuracy = self.validate()
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)

            print(f"Epoch {epoch + 1}/{self.config['rlhf']['reward_model']['epochs']}")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")

            # 保存最佳模型
            if val_accuracy > self.best_accuracy:
                self.best_accuracy = val_accuracy
                self.save_checkpoint(is_best=True)
                print(f"  新的最佳奖励模型! Val Acc: {val_accuracy:.4f}")

            # 定期保存检查点
            if (epoch + 1) % 2 == 0:
                self.save_checkpoint()

        print("奖励模型训练完成!")
        self.plot_training_curves()

    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.train_losses:
            return

        plt.figure(figsize=(15, 5))

        # 损失曲线
        plt.subplot(1, 3, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.title('Reward Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # 准确率曲线
        plt.subplot(1, 3, 2)
        plt.plot(self.train_accuracies, label='Train Acc')
        plt.plot(self.val_accuracies, label='Val Acc')
        plt.title('Reward Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)

        # 损失和准确率对比
        plt.subplot(1, 3, 3)
        plt.plot(self.val_losses, label='Val Loss', color='red')
        plt.plot([1-acc for acc in self.val_accuracies], label='1 - Val Acc', color='blue')
        plt.title('Loss vs (1 - Accuracy)')
        plt.xlabel('Epoch')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        # 保存图片
        output_dir = self.config['rlhf']['reward_model']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'reward_model_training_curves.png'),
                   dpi=300, bbox_inches='tight')
        plt.show()

        print(f"奖励模型训练曲线已保存到: {os.path.join(output_dir, 'reward_model_training_curves.png')}")

    def test_reward_model(self, test_cases: List[Dict[str, str]]):
        """测试奖励模型"""
        print("测试奖励模型...")
        self.reward_model.eval()

        correct_predictions = 0
        total_predictions = len(test_cases)

        for i, case in enumerate(test_cases):
            prompt = case['prompt']
            chosen = case['chosen']
            rejected = case['rejected']

            # 编码文本
            chosen_text = prompt + " " + chosen
            rejected_text = prompt + " " + rejected

            chosen_encoded = self.tokenizer.encode_batch(
                [chosen_text], max_length=512, padding=True, truncation=True
            )
            rejected_encoded = self.tokenizer.encode_batch(
                [rejected_text], max_length=512, padding=True, truncation=True
            )

            # 获取奖励分数
            with torch.no_grad():
                chosen_input_ids = torch.tensor(chosen_encoded['input_ids'], dtype=torch.long).to(self.device)
                chosen_attention_mask = torch.tensor(chosen_encoded['attention_mask'], dtype=torch.long).to(self.device)
                rejected_input_ids = torch.tensor(rejected_encoded['input_ids'], dtype=torch.long).to(self.device)
                rejected_attention_mask = torch.tensor(rejected_encoded['attention_mask'], dtype=torch.long).to(self.device)

                chosen_reward = self.reward_model(chosen_input_ids, chosen_attention_mask)
                rejected_reward = self.reward_model(rejected_input_ids, rejected_attention_mask)

                # 检查预测是否正确
                if chosen_reward.item() > rejected_reward.item():
                    correct_predictions += 1

                print(f"测试案例 {i+1}:")
                print(f"  提示: {prompt}")
                print(f"  选择回答: {chosen} (奖励: {chosen_reward.item():.4f})")
                print(f"  拒绝回答: {rejected} (奖励: {rejected_reward.item():.4f})")
                print(f"  预测正确: {'是' if chosen_reward.item() > rejected_reward.item() else '否'}")
                print("-" * 50)

        accuracy = correct_predictions / total_predictions
        print(f"奖励模型测试准确率: {accuracy:.4f} ({correct_predictions}/{total_predictions})")

        return accuracy


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # SFT模型路径
    sft_model_path = "checkpoints/sft/best_sft_model.pt"

    # 创建奖励模型训练管理器
    manager = RewardModelTrainingManager(
        config_path="configs/rlhf_config.yaml",
        base_model_path=sft_model_path,
        device=device
    )

    # 准备数据和模型
    manager.prepare_data()
    manager.prepare_model()

    # 开始训练
    manager.train()

    # 测试奖励模型
    test_cases = [
        {
            'prompt': '请解释什么是学习？',
            'chosen': '学习是一种重要的人生能力和素质。它具有以下重要特点：系统性强、目标明确、方法科学。在实际应用中，可以帮助我们更好地实现个人目标。',
            'rejected': '学习就是一个概念。'
        },
        {
            'prompt': '如何保持健康？',
            'chosen': '要保持健康，建议按照以下步骤：1. 制定详细的计划和明确的目标 2. 采取系统性的行动措施 3. 定期评估效果和调整策略。需要注意的是，过程中要保持耐心和坚持。',
            'rejected': '要保持健康，你就多练习就行了。'
        },
        {
            'prompt': '为什么读书很重要？',
            'chosen': '读书很重要主要是因为：这是人类发展的基本需求，社会发展的必然要求，以及个人成长的内在动力。这些因素相互作用，形成了一个复杂而重要的现象。',
            'rejected': '读书很重要是因为就是这样。'
        }
    ]

    manager.test_reward_model(test_cases)


if __name__ == "__main__":
    main()
