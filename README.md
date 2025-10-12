# 大语言模型完整训练流程（使用模拟数据）

这是一个从零开始实现大语言模型完整训练流程的项目，包括预训练、监督微调(SFT)和强化学习人类反馈(RLHF)。该项目专为学习和理解LLM训练技术细节而设计，使用小型模型架构以便在CPU上训练。

## 🎯 项目特点

- **完整的训练流程**: 预训练 → SFT → RLHF (PPO)
- **CPU友好**: 小型模型架构，约300万参数，适合CPU训练
- **详细注释**: 每个组件都有详细的中文注释和说明
- **模块化设计**: 清晰的代码结构，易于理解和修改
- **可视化**: 训练过程可视化和评估报告
- **交互式推理**: 命令行对话界面

## 📁 项目结构

```
llm/
├── src/                          # 源代码
│   ├── models/                   # 模型定义
│   │   ├── transformer.py       # 小型Transformer模型
│   │   ├── reward_model.py       # 奖励模型
│   │   └── model_utils.py        # 模型工具函数
│   ├── data/                     # 数据处理
│   │   ├── tokenizer.py          # 简单tokenizer实现
│   │   ├── datasets.py           # 数据集类
│   │   └── data_generator.py     # 模拟数据生成器
│   ├── training/                 # 训练脚本
│   │   ├── pretrain.py           # 预训练
│   │   ├── sft.py                # 监督微调
│   │   ├── reward_model_training.py  # 奖励模型训练
│   │   └── ppo.py                # PPO强化学习
│   └── evaluation/               # 评估模块
│       ├── evaluator.py          # 模型评估器
│       └── interactive_inference.py  # 交互式推理
├── configs/                      # 配置文件
│   ├── model_config.yaml         # 模型配置
│   ├── pretrain_config.yaml      # 预训练配置
│   ├── sft_config.yaml           # SFT配置
│   └── rlhf_config.yaml          # RLHF配置
├── scripts/                      # 运行脚本
│   ├── generate_data.py          # 生成训练数据
│   ├── run_pretrain.py           # 运行预训练
│   ├── run_sft.py                # 运行SFT
│   ├── run_reward_model.py       # 运行奖励模型训练
│   ├── run_ppo.py                # 运行PPO训练
│   └── run_evaluation.py         # 运行评估
├── data/                         # 数据目录
│   ├── raw/                      # 原始数据
│   └── processed/                # 处理后的数据
├── checkpoints/                  # 模型检查点
├── logs/                         # 训练日志
└── requirements.txt              # 依赖包
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd llm

# 安装依赖
pip install -r requirements.txt
```

### 2. 一键运行（推荐）

使用 `main.py` 可以一键串行运行完整训练流程：

```bash
# 运行完整训练流程（数据生成 → 预训练 → SFT → 奖励模型 → PPO）
python main.py

# 训练完成后自动评估模型
python main.py --eval

# 跳过某些步骤
python main.py --skip-pretrain      # 跳过预训练
python main.py --skip-ppo           # 跳过PPO训练

# 只生成数据，不进行训练
python main.py --only-data
```

**特点：**
- ✅ 自动检查依赖和创建目录
- ✅ 按正确顺序执行所有训练步骤
- ✅ 实时显示进度和耗时
- ✅ 失败时提示是否继续
- ✅ 训练完成后显示详细总结

### 3. 手动分步运行

如果需要更精细的控制，可以手动执行各个步骤：

#### 步骤1: 生成训练数据

```bash
# 生成所有训练阶段需要的模拟数据
python scripts/generate_data.py
```

这将生成：
- `data/processed/pretrain_data.txt` - 预训练文本数据
- `data/processed/sft_data.json` - SFT指令-回答对
- `data/processed/preference_data.json` - 人类偏好数据
- `data/processed/ppo_prompts.txt` - PPO训练提示

#### 步骤2: 预训练
```bash
python scripts/run_pretrain.py
```
- 训练语言建模任务
- 学习基础的语言表示
- 保存模型到 `checkpoints/pretrain/`

#### 步骤3: 监督微调(SFT)
```bash
python scripts/run_sft.py
```
- 基于预训练模型进行指令微调
- 学习遵循人类指令
- 保存模型到 `checkpoints/sft/`

#### 步骤4: 奖励模型训练
```bash
python scripts/run_reward_model.py
```
- 基于SFT模型训练奖励模型
- 学习人类偏好
- 保存模型到 `checkpoints/reward_model/`

#### 步骤5: PPO强化学习
```bash
python scripts/run_ppo.py
```
- 使用PPO算法优化策略
- 基于奖励模型进行强化学习
- 保存模型到 `checkpoints/ppo/`

### 4. 模型评估

```bash
# 评估特定模型
python scripts/run_evaluation.py --model_path checkpoints/sft/best_sft_model.pt

# 评估PPO模型
python scripts/run_evaluation.py --model_path checkpoints/ppo/ppo_model_episode_100.pt
```

### 5. 交互式对话

```bash
# 与训练好的模型对话
python src/evaluation/interactive_inference.py --model_path checkpoints/sft/best_sft_model.pt
```

## 🏗️ 模型架构

### 小型Transformer模型
- **参数量**: ~300万参数
- **词汇表大小**: 8,000
- **模型维度**: 256
- **注意力头数**: 8
- **层数**: 6
- **前馈网络维度**: 1024
- **最大序列长度**: 512

### 设计考虑
- 适合CPU训练的小型架构
- 保持Transformer的核心组件
- 平衡模型能力和计算资源

## 📊 训练配置

### 预训练
- **学习率**: 5e-4
- **批次大小**: 8
- **训练轮数**: 10
- **任务**: 因果语言建模

### 监督微调(SFT)
- **学习率**: 1e-5
- **批次大小**: 4
- **训练轮数**: 5
- **任务**: 指令跟随

### 奖励模型
- **学习率**: 1e-5
- **批次大小**: 4
- **训练轮数**: 3
- **损失**: Bradley-Terry排序损失

### PPO训练
- **学习率**: 1e-6
- **批次大小**: 4
- **训练回合**: 1000
- **裁剪范围**: 0.2
- **KL系数**: 0.05

## 🔧 自定义配置

所有配置都可以通过修改 `configs/` 目录下的YAML文件进行调整：

- `model_config.yaml` - 模型架构参数
- `pretrain_config.yaml` - 预训练参数
- `sft_config.yaml` - SFT参数
- `rlhf_config.yaml` - RLHF参数

## 📈 监控和可视化

训练过程会自动生成：
- 损失曲线图
- 评估指标图
- 训练日志
- 模型检查点

## 🎮 交互式功能

交互式推理支持以下命令：
- `quit/exit` - 退出程序
- `config` - 查看生成配置
- `set <参数> <值>` - 修改生成参数

例如：
```
set temperature 0.5
set max_new_tokens 150
```

## 📝 技术细节

### Tokenizer
- 简单的字符级tokenizer
- 支持特殊token: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`
- 词汇表大小可配置

### 数据生成
- 基于模板的中文文本生成
- 涵盖多种场景和话题
- 支持不同质量的回答对比

### 奖励模型
- 基于SFT模型的奖励头
- Bradley-Terry损失函数
- 支持偏好排序学习

### PPO实现
- 标准PPO算法
- KL散度正则化
- 支持梯度累积

## 🚨 注意事项

1. **计算资源**: 虽然是小型模型，但完整训练仍需要一定时间
2. **数据质量**: 使用的是模拟数据，实际应用需要高质量真实数据
3. **模型能力**: 小型模型的能力有限，主要用于学习和理解
4. **训练顺序**: 必须按照预训练→SFT→奖励模型→PPO的顺序进行

## 📦 项目文件说明

### 核心文件
- `main.py` - 一键运行完整训练流程的主入口
- `CLAUDE.md` - 为Claude Code提供的项目指南
- `requirements.txt` - Python依赖包列表
- `.gitignore` - Git版本控制忽略规则

### 目录说明
- `src/` - 源代码（模型、数据、训练、评估）
- `configs/` - YAML配置文件
- `scripts/` - 独立运行脚本
- `data/` - 训练数据（被gitignore，需要自行生成）
- `checkpoints/` - 模型检查点（被gitignore，训练时生成）
- `logs/` - 训练日志（被gitignore，训练时生成）

### 版本控制
项目使用Git进行版本控制，以下文件/目录已被忽略（不会提交到仓库）：
- 训练生成的文件：`checkpoints/`, `logs/`, `data/processed/`
- Python缓存：`__pycache__/`, `*.pyc`
- 模型文件：`*.pt`, `*.pth`
- IDE配置：`.vscode/`, `.idea/`
- Claude Code相关：`.claude/`

首次克隆项目后，需要运行 `python main.py --only-data` 生成训练数据。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

贡献指南：
1. Fork本项目
2. 创建您的特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交您的更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启一个Pull Request

## 📄 许可证

MIT License

## 🙏 致谢

本项目参考了多个开源项目和研究论文，感谢开源社区的贡献！
