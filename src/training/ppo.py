"""
PPO (Proximal Policy Optimization) 实现
用于RLHF的强化学习训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

# 导入自定义模块
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.transformer import SmallTransformerLM
from src.models.reward_model import RewardModel
from src.models.model_utils import save_model, load_model, print_model_info
from src.data.tokenizer import SimpleTokenizer, load_tokenizer
from src.data.datasets import PPODataset, create_dataloader, load_text_data, ppo_collate_fn
from src.data.data_generator import DataGenerator


class PPOTrainer:
    """PPO训练器"""
    
    def __init__(self, config_path: str, actor_model_path: str, reward_model_path: str,
                 device: torch.device = torch.device('cpu')):
        """
        Args:
            config_path: 配置文件路径
            actor_model_path: 演员模型路径（SFT模型）
            reward_model_path: 奖励模型路径
            device: 训练设备
        """
        self.device = device
        self.config = self._load_config(config_path)
        self.actor_model_path = actor_model_path
        self.reward_model_path = reward_model_path
        
        # 初始化组件
        self.actor_model = None      # 策略模型（要训练的）
        self.ref_model = None        # 参考模型（固定的SFT模型）
        self.reward_model = None     # 奖励模型
        self.tokenizer = None
        self.optimizer = None
        self.data_loader = None
        
        # 训练状态
        self.current_episode = 0
        self.episode_rewards = []
        self.episode_kl_divs = []
        self.episode_losses = []
        
        print(f"PPO训练器初始化完成，使用设备: {device}")
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def prepare_data(self):
        """准备训练数据"""
        print("准备PPO训练数据...")
        
        # 检查数据是否存在，不存在则生成
        data_path = self.config['rlhf']['ppo']['prompt_data_path']
        if not os.path.exists(data_path):
            print("PPO提示数据不存在，正在生成...")
            generator = DataGenerator()
            generator.generate_ppo_prompts(num_samples=300, save_path=data_path)
        
        # 加载文本数据
        prompts = load_text_data(data_path)
        
        # 加载tokenizer
        tokenizer_path = "data/processed/tokenizer.pkl"
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer文件不存在: {tokenizer_path}。请先运行预训练。")
        
        self.tokenizer = load_tokenizer(tokenizer_path)
        
        # 创建数据集 - 使用更合理的prompt最大长度
        dataset = PPODataset(
            prompts=prompts,
            tokenizer=self.tokenizer,
            max_length=128  # 减少到128，为生成预留空间
        )
        
        # 创建数据加载器，使用自定义collate function
        self.data_loader = create_dataloader(
            dataset,
            batch_size=self.config['rlhf']['ppo']['batch_size'],
            shuffle=True,
            num_workers=0,
            collate_fn=ppo_collate_fn
        )
        
        print(f"PPO数据集大小: {len(dataset)}")
    
    def prepare_models(self):
        """准备模型"""
        print("准备PPO模型...")
        
        # 从配置文件加载模型配置
        model_config_path = "configs/model_config.yaml"
        with open(model_config_path, 'r', encoding='utf-8') as f:
            model_config = yaml.safe_load(f)['model']
        
        # 创建演员模型（策略模型）
        self.actor_model = SmallTransformerLM(
            vocab_size=model_config['vocab_size'],
            d_model=model_config['d_model'],
            n_heads=model_config['n_heads'],
            n_layers=model_config['n_layers'],
            d_ff=model_config['d_ff'],
            max_seq_len=model_config['max_seq_len'],
            dropout=model_config['dropout']
        )
        
        # 创建参考模型（固定的SFT模型）
        self.ref_model = SmallTransformerLM(
            vocab_size=model_config['vocab_size'],
            d_model=model_config['d_model'],
            n_heads=model_config['n_heads'],
            n_layers=model_config['n_layers'],
            d_ff=model_config['d_ff'],
            max_seq_len=model_config['max_seq_len'],
            dropout=model_config['dropout']
        )
        
        # 加载SFT模型权重
        if os.path.exists(self.actor_model_path):
            print(f"加载SFT模型权重: {self.actor_model_path}")
            checkpoint = torch.load(self.actor_model_path, map_location=self.device)
            
            # 处理位置编码矩阵大小不匹配的问题
            state_dict = checkpoint['model_state_dict']

            # 检查位置编码矩阵是否需要调整
            pe_key = 'pos_encoding.pe'
            if pe_key in state_dict:
                saved_pe_shape = state_dict[pe_key].shape
                current_pe_shape = self.actor_model.state_dict()[pe_key].shape

                if saved_pe_shape != current_pe_shape:
                    print(f"警告: SFT模型位置编码矩阵大小不匹配")
                    print(f"保存的模型: {saved_pe_shape}, 当前模型: {current_pe_shape}")

                    # 如果当前模型的位置编码更小，截取保存的位置编码
                    if current_pe_shape[0] <= saved_pe_shape[0]:
                        state_dict[pe_key] = state_dict[pe_key][:current_pe_shape[0], :, :]
                        print(f"截取SFT位置编码矩阵到: {state_dict[pe_key].shape}")
                    else:
                        # 如果当前模型需要更大的位置编码，使用当前模型的位置编码
                        print("使用当前SFT模型的位置编码矩阵")
                        del state_dict[pe_key]

            # 加载到演员模型和参考模型
            self.actor_model.load_state_dict(state_dict, strict=False)
            self.ref_model.load_state_dict(state_dict, strict=False)
            
            print("SFT权重加载成功!")
        else:
            print(f"警告: SFT模型文件不存在: {self.actor_model_path}")
        
        # 移动模型到设备
        self.actor_model = self.actor_model.to(self.device)
        self.ref_model = self.ref_model.to(self.device)
        
        # 冻结参考模型
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()
        
        # 加载奖励模型
        if os.path.exists(self.reward_model_path):
            print(f"加载奖励模型: {self.reward_model_path}")
            
            # 创建基础模型用于奖励模型
            base_model = SmallTransformerLM(
                vocab_size=model_config['vocab_size'],
                d_model=model_config['d_model'],
                n_heads=model_config['n_heads'],
                n_layers=model_config['n_layers'],
                d_ff=model_config['d_ff'],
                max_seq_len=model_config['max_seq_len'],
                dropout=model_config['dropout']
            )
            
            self.reward_model = RewardModel(base_model)
            
            # 加载奖励模型权重
            checkpoint = torch.load(self.reward_model_path, map_location=self.device)

            # 处理位置编码矩阵大小不匹配的问题
            state_dict = checkpoint['model_state_dict']
            current_state_dict = self.reward_model.state_dict()

            # 检查位置编码矩阵是否需要调整
            pe_key = 'base_model.pos_encoding.pe'
            if pe_key in state_dict and pe_key in current_state_dict:
                saved_pe_shape = state_dict[pe_key].shape
                current_pe_shape = current_state_dict[pe_key].shape

                if saved_pe_shape != current_pe_shape:
                    print(f"警告: 位置编码矩阵大小不匹配")
                    print(f"保存的模型: {saved_pe_shape}, 当前模型: {current_pe_shape}")

                    # 如果当前模型的位置编码更小，截取保存的位置编码
                    if current_pe_shape[0] <= saved_pe_shape[0]:
                        state_dict[pe_key] = state_dict[pe_key][:current_pe_shape[0], :, :]
                        print(f"截取位置编码矩阵到: {state_dict[pe_key].shape}")
                    else:
                        # 如果当前模型需要更大的位置编码，使用当前模型的位置编码
                        print("使用当前模型的位置编码矩阵")
                        del state_dict[pe_key]

            # 加载调整后的状态字典
            self.reward_model.load_state_dict(state_dict, strict=False)
            
            self.reward_model = self.reward_model.to(self.device)
            self.reward_model.eval()
            
            # 冻结奖励模型
            for param in self.reward_model.parameters():
                param.requires_grad = False
            
            print("奖励模型加载成功!")
        else:
            print(f"警告: 奖励模型文件不存在: {self.reward_model_path}")
            print("将使用简单的长度奖励")
        
        # 打印模型信息
        print_model_info(self.actor_model, "PPO演员模型")
        
        # 创建优化器
        self.optimizer = optim.AdamW(
            self.actor_model.parameters(),
            lr=self.config['rlhf']['ppo']['learning_rate'],
            weight_decay=0.01
        )
    
    def generate_responses(self, prompts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成回答
        Args:
            prompts: 提示张量 [batch_size, prompt_len]
        Returns:
            responses: 完整序列 [batch_size, total_len]
            response_masks: 回答部分的掩码 [batch_size, total_len]
        """
        self.actor_model.eval()
        
        batch_size = prompts.size(0)
        max_new_tokens = self.config['rlhf']['ppo']['max_new_tokens']
        
        responses = []
        response_masks = []
        
        with torch.no_grad():
            for i in range(batch_size):
                prompt = prompts[i:i+1]  # [1, prompt_len]
                prompt_len = prompt.size(1)

                # 动态调整max_new_tokens，确保不超过模型限制
                available_space = self.actor_model.max_seq_len - prompt_len
                actual_max_new_tokens = min(max_new_tokens, available_space - 1)  # 预留1个token的缓冲

                if actual_max_new_tokens <= 0:
                    print(f"警告: prompt长度 {prompt_len} 过长，无法生成新token")
                    # 使用原始prompt作为响应
                    generated = prompt
                else:
                    # 生成回答
                    generated = self.actor_model.generate(
                        prompt,
                        max_new_tokens=actual_max_new_tokens,
                        temperature=self.config['rlhf']['ppo']['temperature'],
                        top_p=self.config['rlhf']['ppo']['top_p'],
                        do_sample=self.config['rlhf']['ppo']['do_sample']
                    )
                
                # 创建回答掩码
                prompt_len = prompt.size(1)
                total_len = generated.size(1)
                response_mask = torch.zeros(total_len, dtype=torch.bool)
                response_mask[prompt_len:] = True
                
                responses.append(generated.squeeze(0))
                response_masks.append(response_mask)
        
        # 填充到相同长度
        max_len = max(r.size(0) for r in responses)
        
        padded_responses = []
        padded_masks = []
        
        for response, mask in zip(responses, response_masks):
            if response.size(0) < max_len:
                pad_len = max_len - response.size(0)
                response = torch.cat([response, torch.full((pad_len,), self.tokenizer.pad_token_id)])
                mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.bool)])
            
            padded_responses.append(response)
            padded_masks.append(mask)
        
        responses = torch.stack(padded_responses).to(self.device)
        response_masks = torch.stack(padded_masks).to(self.device)
        
        return responses, response_masks

    def compute_rewards(self, responses: torch.Tensor, response_masks: torch.Tensor) -> torch.Tensor:
        """
        计算奖励
        Args:
            responses: 完整序列 [batch_size, seq_len]
            response_masks: 回答部分的掩码 [batch_size, seq_len]
        Returns:
            rewards: 奖励分数 [batch_size]
        """
        if self.reward_model is not None:
            # 使用训练好的奖励模型
            with torch.no_grad():
                # 创建attention mask
                attention_mask = (responses != self.tokenizer.pad_token_id).long()
                rewards = self.reward_model(responses, attention_mask).squeeze(-1)
        else:
            # 使用简单的长度奖励（作为fallback）
            response_lengths = response_masks.sum(dim=1).float()
            rewards = torch.log(response_lengths + 1)  # 对数长度奖励

        return rewards

    def compute_kl_penalty(self, responses: torch.Tensor, response_masks: torch.Tensor) -> torch.Tensor:
        """
        计算KL散度惩罚
        Args:
            responses: 完整序列 [batch_size, seq_len]
            response_masks: 回答部分的掩码 [batch_size, seq_len]
        Returns:
            kl_penalties: KL散度惩罚 [batch_size]
        """
        self.actor_model.eval()
        self.ref_model.eval()

        with torch.no_grad():
            # 获取演员模型和参考模型的logits
            actor_logits = self.actor_model(responses)
            ref_logits = self.ref_model(responses)

            # 计算概率分布
            actor_probs = F.softmax(actor_logits, dim=-1)
            ref_probs = F.softmax(ref_logits, dim=-1)

            # 计算KL散度
            kl_div = F.kl_div(
                F.log_softmax(actor_logits, dim=-1),
                ref_probs,
                reduction='none'
            ).sum(dim=-1)  # [batch_size, seq_len]

            # 只计算回答部分的KL散度
            kl_div = kl_div * response_masks.float()
            kl_penalties = kl_div.sum(dim=1) / (response_masks.sum(dim=1).float() + 1e-8)

        return kl_penalties

    def compute_advantages(self, rewards: torch.Tensor, kl_penalties: torch.Tensor) -> torch.Tensor:
        """
        计算优势函数
        Args:
            rewards: 奖励分数 [batch_size]
            kl_penalties: KL散度惩罚 [batch_size]
        Returns:
            advantages: 优势值 [batch_size]
        """
        # 总奖励 = 原始奖励 - KL惩罚
        total_rewards = rewards - self.config['rlhf']['ppo']['kl_coef'] * kl_penalties

        # 简单的优势计算（可以改进为GAE）
        advantages = total_rewards - total_rewards.mean()

        return advantages

    def ppo_loss(self, responses: torch.Tensor, response_masks: torch.Tensor,
                 old_log_probs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
        """
        计算PPO损失
        Args:
            responses: 完整序列 [batch_size, seq_len]
            response_masks: 回答部分的掩码 [batch_size, seq_len]
            old_log_probs: 旧的对数概率 [batch_size]
            advantages: 优势值 [batch_size]
        Returns:
            loss: PPO损失
        """
        self.actor_model.train()

        # 获取当前策略的logits
        logits = self.actor_model(responses)

        # 计算当前策略的对数概率
        log_probs = F.log_softmax(logits, dim=-1)

        # 计算每个token的对数概率
        token_log_probs = log_probs.gather(2, responses.unsqueeze(-1)).squeeze(-1)

        # 只考虑回答部分
        token_log_probs = token_log_probs * response_masks.float()

        # 计算序列的总对数概率
        new_log_probs = token_log_probs.sum(dim=1) / (response_masks.sum(dim=1).float() + 1e-8)

        # 计算概率比率
        ratio = torch.exp(new_log_probs - old_log_probs)

        # PPO裁剪
        clip_range = self.config['rlhf']['ppo']['clip_range']
        clipped_ratio = torch.clamp(ratio, 1 - clip_range, 1 + clip_range)

        # 计算策略损失
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        return policy_loss

    def train_episode(self) -> Dict[str, float]:
        """训练一个episode"""
        episode_stats = defaultdict(list)

        for batch in tqdm(self.data_loader, desc=f"PPO Episode {self.current_episode + 1}"):
            prompts = batch['input_ids'].to(self.device)

            # 生成回答
            responses, response_masks = self.generate_responses(prompts)

            # 计算奖励
            rewards = self.compute_rewards(responses, response_masks)

            # 计算KL惩罚
            kl_penalties = self.compute_kl_penalty(responses, response_masks)

            # 计算优势
            advantages = self.compute_advantages(rewards, kl_penalties)

            # 获取旧的对数概率（用于PPO）
            with torch.no_grad():
                old_logits = self.actor_model(responses)
                old_log_probs = F.log_softmax(old_logits, dim=-1)
                old_token_log_probs = old_log_probs.gather(2, responses.unsqueeze(-1)).squeeze(-1)
                old_token_log_probs = old_token_log_probs * response_masks.float()
                old_log_probs = old_token_log_probs.sum(dim=1) / (response_masks.sum(dim=1).float() + 1e-8)

            # PPO更新
            for _ in range(self.config['rlhf']['ppo']['ppo_epochs']):
                self.optimizer.zero_grad()

                # 计算PPO损失
                loss = self.ppo_loss(responses, response_masks, old_log_probs, advantages)

                # 反向传播
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.actor_model.parameters(),
                    self.config['rlhf']['ppo']['max_grad_norm']
                )

                # 更新参数
                self.optimizer.step()

            # 记录统计信息
            episode_stats['rewards'].extend(rewards.cpu().tolist())
            episode_stats['kl_penalties'].extend(kl_penalties.cpu().tolist())
            episode_stats['advantages'].extend(advantages.cpu().tolist())
            episode_stats['loss'].append(loss.item())

        # 计算episode平均值
        avg_stats = {
            'avg_reward': np.mean(episode_stats['rewards']),
            'avg_kl_penalty': np.mean(episode_stats['kl_penalties']),
            'avg_advantage': np.mean(episode_stats['advantages']),
            'avg_loss': np.mean(episode_stats['loss'])
        }

        return avg_stats

    def train(self):
        """开始PPO训练"""
        print("开始PPO训练...")
        print(f"训练配置:")
        print(f"  - Episodes: {self.config['rlhf']['ppo']['total_episodes']}")
        print(f"  - Batch size: {self.config['rlhf']['ppo']['batch_size']}")
        print(f"  - Learning rate: {self.config['rlhf']['ppo']['learning_rate']}")
        print(f"  - KL coefficient: {self.config['rlhf']['ppo']['kl_coef']}")
        print(f"  - 设备: {self.device}")

        for episode in range(self.config['rlhf']['ppo']['total_episodes']):
            self.current_episode = episode

            # 训练一个episode
            stats = self.train_episode()

            # 记录统计信息
            self.episode_rewards.append(stats['avg_reward'])
            self.episode_kl_divs.append(stats['avg_kl_penalty'])
            self.episode_losses.append(stats['avg_loss'])

            # 打印进度
            print(f"Episode {episode + 1}/{self.config['rlhf']['ppo']['total_episodes']}")
            print(f"  Avg Reward: {stats['avg_reward']:.4f}")
            print(f"  Avg KL Penalty: {stats['avg_kl_penalty']:.4f}")
            print(f"  Avg Loss: {stats['avg_loss']:.4f}")

            # 定期保存模型
            if (episode + 1) % self.config['rlhf']['ppo']['save_freq'] == 0:
                self.save_checkpoint(episode)

        print("PPO训练完成!")
        self.plot_training_curves()

    def save_checkpoint(self, episode: int):
        """保存检查点"""
        output_dir = self.config['rlhf']['ppo']['output_dir']
        os.makedirs(output_dir, exist_ok=True)

        checkpoint_path = os.path.join(output_dir, f"ppo_model_episode_{episode + 1}.pt")
        save_model(
            model=self.actor_model,
            save_path=checkpoint_path,
            optimizer=self.optimizer,
            epoch=episode,
            loss=self.episode_losses[-1] if self.episode_losses else 0.0,
            additional_info={
                'config': self.config,
                'tokenizer_vocab_size': len(self.tokenizer.vocab),
                'training_stage': 'ppo',
                'episode_rewards': self.episode_rewards,
                'episode_kl_divs': self.episode_kl_divs
            }
        )

        print(f"PPO模型已保存到: {checkpoint_path}")

    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.episode_rewards:
            return

        plt.figure(figsize=(15, 5))

        # 奖励曲线
        plt.subplot(1, 3, 1)
        plt.plot(self.episode_rewards, label='Average Reward')
        plt.title('PPO Training Rewards')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.legend()
        plt.grid(True)

        # KL散度曲线
        plt.subplot(1, 3, 2)
        plt.plot(self.episode_kl_divs, label='KL Divergence')
        plt.title('PPO KL Divergence')
        plt.xlabel('Episode')
        plt.ylabel('KL Divergence')
        plt.legend()
        plt.grid(True)

        # 损失曲线
        plt.subplot(1, 3, 3)
        plt.plot(self.episode_losses, label='Policy Loss')
        plt.title('PPO Policy Loss')
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        # 保存图片
        output_dir = self.config['rlhf']['ppo']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'ppo_training_curves.png'),
                   dpi=300, bbox_inches='tight')
        plt.show()

        print(f"PPO训练曲线已保存到: {os.path.join(output_dir, 'ppo_training_curves.png')}")

    def generate_sample_responses(self, test_prompts: List[str]) -> List[str]:
        """生成样本回答"""
        print("生成样本回答...")
        self.actor_model.eval()

        responses = []

        for prompt in tqdm(test_prompts, desc="生成回答"):
            # 编码提示
            input_ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=True)],
                                   dtype=torch.long).to(self.device)

            # 生成回答
            with torch.no_grad():
                generated_ids = self.actor_model.generate(
                    input_ids,
                    max_new_tokens=self.config['rlhf']['ppo']['max_new_tokens'],
                    temperature=self.config['rlhf']['ppo']['temperature'],
                    top_p=self.config['rlhf']['ppo']['top_p'],
                    do_sample=self.config['rlhf']['ppo']['do_sample']
                )

            # 解码生成的文本
            generated_text = self.tokenizer.decode(generated_ids[0].tolist())

            # 提取回答部分
            if prompt in generated_text:
                response = generated_text.split(prompt, 1)[-1].strip()
            else:
                response = generated_text

            responses.append(response)

        return responses


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 模型路径
    actor_model_path = "checkpoints/sft/best_sft_model.pt"
    reward_model_path = "checkpoints/reward_model/best_reward_model.pt"

    # 创建PPO训练器
    trainer = PPOTrainer(
        config_path="configs/rlhf_config.yaml",
        actor_model_path=actor_model_path,
        reward_model_path=reward_model_path,
        device=device
    )

    # 准备数据和模型
    trainer.prepare_data()
    trainer.prepare_models()

    # 开始训练
    trainer.train()

    # 生成样本回答
    test_prompts = [
        "请解释什么是学习？",
        "如何保持健康？",
        "为什么读书很重要？",
        "请给我一些时间管理的建议。",
        "如何提高沟通能力？"
    ]

    print("\n生成样本回答:")
    responses = trainer.generate_sample_responses(test_prompts)

    for prompt, response in zip(test_prompts, responses):
        print(f"\n提示: {prompt}")
        print(f"回答: {response}")
        print("-" * 50)


if __name__ == "__main__":
    main()
