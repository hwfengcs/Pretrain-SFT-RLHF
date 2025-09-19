"""
监督微调(SFT)脚本
实现指令跟随任务的微调过程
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
from src.models.model_utils import save_model, load_model, print_model_info
from src.data.tokenizer import SimpleTokenizer, load_tokenizer
from src.data.datasets import SFTDataset, create_dataloader, load_json_data, sft_collate_fn
from src.data.data_generator import DataGenerator


class SFTTrainer:
    """监督微调训练器"""
    
    def __init__(self, config_path: str, pretrain_model_path: str, 
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            config_path: 配置文件路径
            pretrain_model_path: 预训练模型路径
            device: 训练设备
        """
        self.device = device
        self.config = self._load_config(config_path)
        self.pretrain_model_path = pretrain_model_path
        
        # 初始化组件
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        self.val_loader = None
        
        # 训练状态
        self.current_epoch = 0
        self.current_step = 0
        self.best_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        print(f"SFT训练器初始化完成，使用设备: {device}")
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def prepare_data(self):
        """准备训练数据"""
        print("准备SFT训练数据...")
        
        # 检查数据是否存在，不存在则生成
        data_path = self.config['sft']['data_path']
        if not os.path.exists(data_path):
            print("SFT数据不存在，正在生成...")
            generator = DataGenerator()
            generator.generate_sft_data(num_samples=800, save_path=data_path)
        
        # 加载JSON数据
        data = load_json_data(data_path)
        
        # 加载tokenizer
        tokenizer_path = "data/processed/tokenizer.pkl"
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer文件不存在: {tokenizer_path}。请先运行预训练。")
        
        self.tokenizer = load_tokenizer(tokenizer_path)
        
        # 创建数据集
        dataset = SFTDataset(
            data=data,
            tokenizer=self.tokenizer,
            max_input_length=self.config['sft']['max_input_length'],
            max_output_length=self.config['sft']['max_output_length']
        )
        
        # 分割训练集和验证集
        train_size = int(self.config['sft']['train_split'] * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        # 创建数据加载器
        self.train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['sft']['batch_size'],
            shuffle=True,
            num_workers=0,
            collate_fn=sft_collate_fn
        )

        self.val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['sft']['batch_size'],
            shuffle=False,
            num_workers=0,
            collate_fn=sft_collate_fn
        )
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(val_dataset)}")
    
    def prepare_model(self):
        """准备模型"""
        print("准备SFT模型...")
        
        # 从配置文件加载模型配置
        model_config_path = "configs/model_config.yaml"
        with open(model_config_path, 'r', encoding='utf-8') as f:
            model_config = yaml.safe_load(f)['model']
        
        # 创建模型
        self.model = SmallTransformerLM(
            vocab_size=model_config['vocab_size'],
            d_model=model_config['d_model'],
            n_heads=model_config['n_heads'],
            n_layers=model_config['n_layers'],
            d_ff=model_config['d_ff'],
            max_seq_len=model_config['max_seq_len'],
            dropout=model_config['dropout']
        )
        
        # 加载预训练权重
        if os.path.exists(self.pretrain_model_path):
            print(f"加载预训练模型: {self.pretrain_model_path}")
            checkpoint = torch.load(self.pretrain_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("预训练权重加载成功!")
        else:
            print(f"警告: 预训练模型文件不存在: {self.pretrain_model_path}")
            print("将从随机初始化开始训练")
        
        self.model = self.model.to(self.device)
        
        # 打印模型信息
        print_model_info(self.model, "SFT微调模型")
        
        # 创建优化器（使用更小的学习率）
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['sft']['learning_rate'],
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 创建学习率调度器
        total_steps = len(self.train_loader) * self.config['sft']['epochs']
        warmup_steps = int(total_steps * self.config['sft']['warmup_ratio'])
        
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config['sft']['learning_rate'],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos'
        )
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"SFT Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # 移动数据到设备
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            logits = self.model(input_ids)
            
            # 计算损失（只对非-100的标签计算损失）
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            
            # 梯度累积
            if hasattr(self.config['sft'], 'gradient_accumulation_steps'):
                loss = loss / self.config['sft']['gradient_accumulation_steps']
            
            # 反向传播
            loss.backward()
            
            # 梯度累积步骤
            if (batch_idx + 1) % self.config['sft'].get('gradient_accumulation_steps', 1) == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                # 更新参数
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
            
            # 更新统计信息
            total_loss += loss.item() * self.config['sft'].get('gradient_accumulation_steps', 1)
            self.current_step += 1
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })
            
            # 定期保存模型
            if self.current_step % self.config['sft']['save_steps'] == 0:
                self.save_checkpoint()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self) -> float:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="SFT Validating"):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits = self.model(input_ids)
                loss = nn.CrossEntropyLoss(ignore_index=-100)(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1)
                )
                
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def save_checkpoint(self, is_best: bool = False):
        """保存检查点"""
        output_dir = self.config['sft']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存当前检查点
        checkpoint_path = os.path.join(output_dir, f"checkpoint_step_{self.current_step}.pt")
        save_model(
            model=self.model,
            save_path=checkpoint_path,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=self.current_epoch,
            step=self.current_step,
            loss=self.train_losses[-1] if self.train_losses else 0.0,
            additional_info={
                'config': self.config,
                'tokenizer_vocab_size': len(self.tokenizer.vocab),
                'training_stage': 'sft'
            }
        )
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(output_dir, "best_sft_model.pt")
            save_model(
                model=self.model,
                save_path=best_path,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=self.current_epoch,
                step=self.current_step,
                loss=self.val_losses[-1] if self.val_losses else 0.0,
                additional_info={
                    'config': self.config,
                    'tokenizer_vocab_size': len(self.tokenizer.vocab),
                    'training_stage': 'sft'
                }
            )

    def train(self):
        """开始SFT训练"""
        print("开始监督微调(SFT)...")
        print(f"训练配置:")
        print(f"  - Epochs: {self.config['sft']['epochs']}")
        print(f"  - Batch size: {self.config['sft']['batch_size']}")
        print(f"  - Learning rate: {self.config['sft']['learning_rate']}")
        print(f"  - 设备: {self.device}")

        for epoch in range(self.config['sft']['epochs']):
            self.current_epoch = epoch

            # 训练一个epoch
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            # 验证
            if epoch % self.config['sft']['eval_steps'] == 0 or epoch == self.config['sft']['epochs'] - 1:
                val_loss = self.validate()
                self.val_losses.append(val_loss)

                print(f"Epoch {epoch + 1}/{self.config['sft']['epochs']}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}")

                # 保存最佳模型
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.save_checkpoint(is_best=True)
                    print(f"  新的最佳SFT模型! Val Loss: {val_loss:.4f}")

        print("SFT训练完成!")
        self.plot_training_curves()

    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.train_losses:
            return

        plt.figure(figsize=(12, 4))

        # 训练损失
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.title('SFT Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # 验证损失
        if self.val_losses:
            plt.subplot(1, 2, 2)
            val_epochs = [i * self.config['sft']['eval_steps'] for i in range(len(self.val_losses))]
            if len(self.val_losses) > len(val_epochs):
                val_epochs.append(self.config['sft']['epochs'] - 1)

            plt.plot(val_epochs[:len(self.val_losses)], self.val_losses, label='Val Loss', color='orange')
            plt.title('SFT Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)

        plt.tight_layout()

        # 保存图片
        output_dir = self.config['sft']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'sft_training_curves.png'), dpi=300, bbox_inches='tight')
        plt.show()

        print(f"SFT训练曲线已保存到: {os.path.join(output_dir, 'sft_training_curves.png')}")

    def evaluate_instruction_following(self, test_instructions: List[str]) -> List[str]:
        """评估指令跟随能力"""
        self.model.eval()
        responses = []

        print("评估指令跟随能力...")

        for instruction in tqdm(test_instructions, desc="生成回答"):
            # 编码指令
            input_ids = torch.tensor([self.tokenizer.encode(instruction, add_special_tokens=True)],
                                   dtype=torch.long).to(self.device)

            # 生成回答
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=100,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True
                )

            # 解码生成的文本
            generated_text = self.tokenizer.decode(generated_ids[0].tolist())

            # 提取回答部分（去除原始指令）
            if instruction in generated_text:
                response = generated_text.split(instruction, 1)[-1].strip()
            else:
                response = generated_text

            responses.append(response)

        return responses


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 预训练模型路径
    pretrain_model_path = "checkpoints/pretrain/best_model.pt"

    # 创建SFT训练器
    trainer = SFTTrainer(
        config_path="configs/sft_config.yaml",
        pretrain_model_path=pretrain_model_path,
        device=device
    )

    # 准备数据和模型
    trainer.prepare_data()
    trainer.prepare_model()

    # 开始训练
    trainer.train()

    # 评估指令跟随能力
    test_instructions = [
        "请解释什么是学习？",
        "如何保持健康？",
        "为什么读书很重要？",
        "请给我一些时间管理的建议。",
        "如何提高沟通能力？"
    ]

    print("\n评估指令跟随能力:")
    responses = trainer.evaluate_instruction_following(test_instructions)

    for instruction, response in zip(test_instructions, responses):
        print(f"\n指令: {instruction}")
        print(f"回答: {response}")
        print("-" * 50)


if __name__ == "__main__":
    main()
