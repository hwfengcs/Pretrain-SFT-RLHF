"""
预训练脚本
实现语言建模的预训练过程
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import yaml
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

# 导入自定义模块
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.transformer import SmallTransformerLM
from src.models.model_utils import save_model, load_model, print_model_info
from src.data.tokenizer import SimpleTokenizer, create_tokenizer_from_texts
from src.data.datasets import PretrainDataset, create_dataloader, load_text_data
from src.data.data_generator import DataGenerator


class PretrainTrainer:
    """预训练训练器"""
    
    def __init__(self, config_path: str, model_config_path: str = "configs/model_config.yaml",
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            config_path: 预训练配置文件路径
            model_config_path: 模型配置文件路径
            device: 训练设备
        """
        self.device = device
        self.config = self._load_config(config_path)
        self.model_config = self._load_config(model_config_path)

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

        print(f"预训练器初始化完成，使用设备: {device}")

    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def prepare_data(self):
        """准备训练数据"""
        print("准备训练数据...")
        
        # 检查数据是否存在，不存在则生成
        data_path = self.config['pretrain']['data_path']
        if not os.path.exists(data_path):
            print("训练数据不存在，正在生成...")
            generator = DataGenerator()
            generator.generate_pretrain_data(num_samples=2000, save_path=data_path)
        
        # 加载文本数据
        texts = load_text_data(data_path)
        
        # 创建或加载tokenizer
        tokenizer_path = "data/processed/tokenizer.pkl"
        if os.path.exists(tokenizer_path):
            print("加载已有的tokenizer...")
            self.tokenizer = SimpleTokenizer()
            self.tokenizer.load(tokenizer_path)
        else:
            print("创建新的tokenizer...")
            self.tokenizer = create_tokenizer_from_texts(
                texts,
                vocab_size=self.model_config['model']['vocab_size'],
                save_path=tokenizer_path
            )
        
        # 创建数据集
        dataset = PretrainDataset(
            texts=texts,
            tokenizer=self.tokenizer,
            max_length=self.model_config['model']['max_seq_len']
        )
        
        # 分割训练集和验证集
        train_size = int(self.config['pretrain']['train_split'] * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        # 创建数据加载器
        self.train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['pretrain']['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        self.val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['pretrain']['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(val_dataset)}")
    
    def prepare_model(self):
        """准备模型"""
        print("准备模型...")
        
        # 创建模型
        self.model = SmallTransformerLM(
            vocab_size=self.model_config['model']['vocab_size'],
            d_model=self.model_config['model']['d_model'],
            n_heads=self.model_config['model']['n_heads'],
            n_layers=self.model_config['model']['n_layers'],
            d_ff=self.model_config['model']['d_ff'],
            max_seq_len=self.model_config['model']['max_seq_len'],
            dropout=self.model_config['model']['dropout']
        )
        
        self.model = self.model.to(self.device)
        
        # 打印模型信息
        print_model_info(self.model, "小型Transformer语言模型")
        
        # 创建优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['pretrain']['learning_rate'],
            weight_decay=self.model_config['training']['weight_decay'],
            betas=(self.model_config['training']['beta1'], self.model_config['training']['beta2']),
            eps=self.model_config['training']['eps']
        )
        
        # 创建学习率调度器
        total_steps = len(self.train_loader) * self.config['pretrain']['epochs']
        warmup_steps = int(total_steps * self.config['pretrain']['warmup_ratio'])
        
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config['pretrain']['learning_rate'],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos'
        )
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # 移动数据到设备
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            logits = self.model(input_ids)
            
            # 计算损失
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.model_config['training']['max_grad_norm']
            )
            
            # 更新参数
            self.optimizer.step()
            self.scheduler.step()
            
            # 更新统计信息
            total_loss += loss.item()
            self.current_step += 1
            
            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })
            
            # 定期保存模型
            if self.current_step % self.config['pretrain']['save_steps'] == 0:
                self.save_checkpoint()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self) -> float:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits = self.model(input_ids)
                loss = nn.CrossEntropyLoss()(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1)
                )
                
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def save_checkpoint(self, is_best: bool = False):
        """保存检查点"""
        output_dir = self.config['pretrain']['output_dir']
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
                'tokenizer_vocab_size': len(self.tokenizer.vocab)
            }
        )
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(output_dir, "best_model.pt")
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
                    'tokenizer_vocab_size': len(self.tokenizer.vocab)
                }
            )

    def train(self):
        """开始训练"""
        print("开始预训练...")
        print(f"训练配置:")
        print(f"  - Epochs: {self.config['pretrain']['epochs']}")
        print(f"  - Batch size: {self.config['pretrain']['batch_size']}")
        print(f"  - Learning rate: {self.config['pretrain']['learning_rate']}")
        print(f"  - 设备: {self.device}")

        for epoch in range(self.config['pretrain']['epochs']):
            self.current_epoch = epoch

            # 训练一个epoch
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            # 验证
            if epoch % self.config['pretrain']['eval_steps'] == 0 or epoch == self.config['pretrain']['epochs'] - 1:
                val_loss = self.validate()
                self.val_losses.append(val_loss)

                print(f"Epoch {epoch + 1}/{self.config['pretrain']['epochs']}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}")

                # 保存最佳模型
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.save_checkpoint(is_best=True)
                    print(f"  新的最佳模型! Val Loss: {val_loss:.4f}")

        print("预训练完成!")
        self.plot_training_curves()

    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.train_losses:
            return

        plt.figure(figsize=(12, 4))

        # 训练损失
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.title('Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # 验证损失
        if self.val_losses:
            plt.subplot(1, 2, 2)
            # 创建验证损失对应的epoch
            val_epochs = [i * self.config['pretrain']['eval_steps'] for i in range(len(self.val_losses))]
            if len(self.val_losses) > len(val_epochs):
                val_epochs.append(self.config['pretrain']['epochs'] - 1)

            plt.plot(val_epochs[:len(self.val_losses)], self.val_losses, label='Val Loss', color='orange')
            plt.title('Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)

        plt.tight_layout()

        # 保存图片
        output_dir = self.config['pretrain']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
        plt.show()

        print(f"训练曲线已保存到: {os.path.join(output_dir, 'training_curves.png')}")

    def generate_sample(self, prompt: str = "今天天气", max_new_tokens: int = 50) -> str:
        """生成样本文本"""
        self.model.eval()

        # 编码提示
        input_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long).to(self.device)

        # 生成文本
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_p=0.9,
                do_sample=True
            )

        # 解码生成的文本
        generated_text = self.tokenizer.decode(generated_ids[0].tolist())

        return generated_text


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建训练器
    trainer = PretrainTrainer(
        config_path="configs/pretrain_config.yaml",
        model_config_path="configs/model_config.yaml",
        device=device
    )

    # 准备数据和模型
    trainer.prepare_data()
    trainer.prepare_model()

    # 开始训练
    trainer.train()

    # 生成样本
    print("\n生成样本文本:")
    sample_prompts = ["今天天气", "我喜欢", "学习是", "在公园里"]

    for prompt in sample_prompts:
        generated = trainer.generate_sample(prompt, max_new_tokens=30)
        print(f"提示: '{prompt}' -> 生成: '{generated}'")


if __name__ == "__main__":
    main()
