# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Chinese-language educational project implementing a complete Large Language Model training pipeline from scratch. It covers the full spectrum of modern LLM training: **Pretraining → Supervised Fine-Tuning (SFT) → Reward Model Training → Reinforcement Learning from Human Feedback (RLHF/PPO)**.

**Key Characteristics:**
- Small Transformer model (~3M parameters) designed for CPU training
- Character-level tokenizer for Chinese text
- Simulated training data for educational purposes
- Complete RLHF implementation with PPO algorithm
- All training stages must be executed sequentially

## Common Commands

### One-Click Execution (Recommended)

The `main.py` script in the project root provides a streamlined way to run the entire training pipeline:

```bash
# Run complete training pipeline (data generation → pretrain → SFT → reward model → PPO)
python main.py

# Run with automatic evaluation after training
python main.py --eval

# Skip specific stages
python main.py --skip-pretrain      # Skip pretraining
python main.py --skip-ppo           # Skip PPO training

# Only generate data without training
python main.py --only-data
```

**Features:**
- Automatic dependency checking and directory creation
- Sequential execution in correct order
- Real-time progress and timing information
- Error handling with option to continue
- Detailed summary after completion

### Data Generation
```bash
# Generate all training data (pretrain, SFT, preference, PPO prompts)
python scripts/generate_data.py
```

### Training Pipeline

**Sequential Training (Required Order):**
```bash
# 1. Pretraining - Learn basic language representations
python scripts/run_pretrain.py

# 2. Supervised Fine-Tuning - Learn to follow instructions
python scripts/run_sft.py

# 3. Reward Model - Learn human preferences
python scripts/run_reward_model.py

# 4. PPO Training - Align with human preferences
python scripts/run_ppo.py
```

**Full Automated Pipeline:**
```bash
# Run all training stages automatically
python scripts/run_full_pipeline.py
```

### Model Evaluation
```bash
# Evaluate a specific model checkpoint
python scripts/run_evaluation.py --model_path checkpoints/sft/best_sft_model.pt

# Evaluate PPO model
python scripts/run_evaluation.py --model_path checkpoints/ppo/ppo_model_episode_100.pt
```

### Interactive Inference
```bash
# Chat with a trained model
python src/evaluation/interactive_inference.py --model_path checkpoints/sft/best_sft_model.pt

# Interactive commands:
# - quit/exit: Exit the program
# - config: View generation configuration
# - set <param> <value>: Modify generation parameters (e.g., "set temperature 0.7")
```

### Development and Debugging
```bash
# Check tokenizer status
python -c "from src.data.tokenizer import load_tokenizer; tokenizer = load_tokenizer('data/processed/tokenizer.pkl'); print(f'Vocab size: {len(tokenizer.vocab)}')"

# View model parameter count
python -c "from src.models.transformer import SmallTransformerLM; model = SmallTransformerLM(vocab_size=8000, d_model=64, n_heads=2, n_layers=2); print(f'Total params: {sum(p.numel() for p in model.parameters()):,}')"

# Check generated data
ls -la data/processed/
```

## High-Level Architecture

### Training Pipeline Flow

The project implements a strict sequential training pipeline where each stage depends on the output of the previous stage:

```
1. Data Generation
   └─> Generates: pretrain_data.txt, sft_data.json, preference_data.json, ppo_prompts.txt

2. Pretraining (Causal Language Modeling)
   └─> Input: Raw text data
   └─> Task: Next token prediction
   └─> Output: Base language model (checkpoints/pretrain/)

3. Supervised Fine-Tuning (SFT)
   └─> Input: Base model + instruction-response pairs
   └─> Task: Learn to follow instructions (only compute loss on response portion)
   └─> Output: Instruction-following model (checkpoints/sft/)

4. Reward Model Training
   └─> Input: SFT model + preference data (chosen/rejected pairs)
   └─> Task: Learn to score response quality (Bradley-Terry ranking loss)
   └─> Output: Reward model (checkpoints/reward_model/)

5. PPO Training (RLHF)
   └─> Input: SFT model (policy) + Reward model + prompts
   └─> Task: Optimize policy to maximize rewards with KL regularization
   └─> Output: Aligned model (checkpoints/ppo/)
```

### Core Module Interactions

**Models Layer** (`src/models/`):
- `transformer.py`: Core SmallTransformerLM with multi-head attention, positional encoding, and generation methods (greedy, top-p sampling)
- `reward_model.py`: Reward model built on top of the language model with a scalar reward head
- `model_utils.py`: Shared utilities for model operations

**Data Layer** (`src/data/`):
- `tokenizer.py`: Character-level SimpleTokenizer with special tokens (<PAD>, <UNK>, <BOS>, <EOS>)
- `data_generator.py`: Template-based generator for Chinese text, instruction-response pairs, and preference data
- `datasets.py`: PyTorch Dataset classes for each training stage (PretrainDataset, SFTDataset, etc.)

**Training Layer** (`src/training/`):
- Each training stage has its own trainer class with consistent structure: data preparation, model setup, training loop, evaluation, checkpointing
- `pretrain.py`: Causal language modeling with next-token prediction
- `sft.py`: Instruction tuning with selective loss computation (only on response tokens)
- `reward_model_training.py`: Ranking loss optimization for preference learning
- `ppo.py`: PPO algorithm with clipped ratio, advantage estimation, and KL penalty

**Evaluation Layer** (`src/evaluation/`):
- `evaluator.py`: Metrics computation (perplexity, loss) and model comparison
- `interactive_inference.py`: Command-line chat interface with configurable generation parameters

### Model Architecture Details

**SmallTransformerLM Configuration** (from `configs/model_config.yaml`):
- Vocabulary: 8,000 tokens (character-level)
- Model dimension (d_model): 64
- Attention heads: 2
- Layers: 2
- Feed-forward dimension: 256
- Max sequence length: 256
- Total parameters: ~3M

**Key Implementation Details:**
- Uses causal masking for autoregressive generation
- Implements scaled dot-product attention with √d_k scaling
- Supports both greedy decoding and top-p (nucleus) sampling
- Temperature control for generation randomness
- Weight tying between embedding and output layers

### Data Processing Flow

```
Raw Text → DataGenerator → Tokenizer.encode() → Dataset.__getitem__() → DataLoader → Model
                                                           ↓
                                          Creates input_ids, attention_mask, labels
```

**Important:**
- For SFT: Labels are set to -100 for instruction tokens (only compute loss on response)
- For Pretrain: Labels are input_ids shifted by 1 (predict next token)
- For Reward Model: Uses pairwise data (chosen vs. rejected responses)

## Configuration System

All hyperparameters are managed through YAML files in `configs/`:

- `model_config.yaml`: Model architecture and training hyperparameters
- `pretrain_config.yaml`: Pretraining-specific settings
- `sft_config.yaml`: SFT-specific settings (e.g., gradient accumulation)
- `rlhf_config.yaml`: PPO hyperparameters (clip_range, KL coefficient)

**To modify training behavior:** Edit the relevant YAML file before running training scripts.

## Important Training Considerations

### Sequential Dependency
**CRITICAL:** Each training stage requires the checkpoint from the previous stage:
- SFT requires `checkpoints/pretrain/pretrain_model.pt`
- Reward model requires `checkpoints/sft/best_sft_model.pt`
- PPO requires both SFT model and reward model checkpoints

### Training Order
Never skip stages or train out of order. The pipeline is designed to be sequential.

### Checkpoints
Models are automatically saved in stage-specific directories:
- `checkpoints/pretrain/`
- `checkpoints/sft/`
- `checkpoints/reward_model/`
- `checkpoints/ppo/`

### Performance Optimization
For faster experimentation, you can:
1. Reduce model size in `configs/model_config.yaml` (d_model, n_layers)
2. Decrease training data in `scripts/generate_data.py`
3. Lower batch_size in config files
4. Reduce max_steps/epochs

### Memory Management
The project is designed for CPU training. If memory issues occur:
- Use gradient accumulation (set in SFT/PPO configs)
- Reduce max_seq_len in model_config.yaml
- Decrease batch_size

## PPO Implementation Details

The PPO implementation includes:
- **Clipped surrogate objective:** Prevents large policy updates (clip_range=0.2)
- **Advantage estimation:** Computed from reward model scores
- **KL divergence penalty:** Keeps policy close to reference model (kl_coef=0.05)
- **Multiple PPO epochs:** Updates policy multiple times per batch
- **Gradient accumulation:** Supports larger effective batch sizes

## Testing and Validation

**Quick Validation Test:**
```bash
# Test model generation after each training stage
python src/evaluation/interactive_inference.py --model_path checkpoints/sft/best_sft_model.pt
# Try prompts like: "介绍一下人工智能" or "如何学习Python?"
```

**Compare Model Versions:**
Run evaluation on different checkpoints to observe improvement across training stages.

## Development Notes

- All code comments and documentation are in Chinese
- The tokenizer is character-level, suitable for Chinese without word segmentation
- Training data is synthetic/simulated for educational purposes
- The project prioritizes clarity and educational value over production efficiency
- Model size is intentionally small to enable CPU training and fast iteration

## Common Issues

**Issue: "No such file or directory: 'data/processed/tokenizer.pkl'"**
→ Solution: Run `python scripts/generate_data.py` first

**Issue: "FileNotFoundError for pretrain_model.pt"**
→ Solution: Complete pretraining before running SFT

**Issue: Training is too slow**
→ Solution: Reduce model size in configs/model_config.yaml (set d_model=32, n_layers=1)

**Issue: Model generates repetitive or nonsensical output**
→ Solution: Adjust generation parameters (temperature, top_p) or train longer
