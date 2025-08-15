# Qwen-MaLLaM Replication Project

A comprehensive implementation for training Qwen small models following the MaLLaM (Malaysian Large Language Model) approach. This project implements a 3-model training strategy with extensive benchmarking against MalayMMLU for Malaysian language understanding.

## 🎯 Project Overview

This project replicates the MaLLaM methodology using Qwen models (Qwen2-0.5B and Qwen2-1.5B) instead of Mistral architecture. It implements three distinct training strategies:

1. **Model 1: Baseline** - Original Qwen model with MaLLaM tokenizer adaptation
2. **Model 2: Reset Weights** - Training from scratch with random initialization
3. **Model 3: Continued Training** - Fine-tuning from pretrained weights

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Training Models](#training-models)
- [Evaluation](#evaluation)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Datasets](#datasets)
- [Results](#results)
- [Troubleshooting](#troubleshooting)

## ✨ Features

- **MosaicML Streaming Support**: Efficient handling of 90B+ token datasets
- **MaLLaM BPE Tokenizer**: Full integration with Malaysian language tokenizer
- **DeepSpeed ZeRO-3**: Memory-efficient distributed training
- **MalayMMLU Evaluation**: Comprehensive benchmark suite for Malaysian languages
- **Multi-language Support**: Malay, English, Mandarin, Tamil, Jawi, Arabic
- **Automated Deployment**: FTP and B200s server deployment scripts
- **WandB Integration**: Real-time training monitoring and logging
- **Checkpoint Recovery**: Automatic recovery from training interruptions

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA 11.7+ (for GPU training)
- 40GB+ GPU memory (recommended for full training)
- 500GB+ storage for datasets

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/qwen-mallam-replication.git
cd qwen-mallam-replication
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download datasets:

**Option A: Using the download script (recommended)**
```bash
# Download main MosaicML dataset
python scripts/download_dataset.py --dataset malaysia-ai/mosaic-combine-all --output-dir ./data/mosaic-combine-all

# Or download all datasets
python scripts/download_dataset.py --download-all
```

**Option B: Using huggingface-cli**
```bash
# Install huggingface-hub if not already installed
pip install huggingface-hub

# Download the dataset
huggingface-cli download malaysia-ai/mosaic-combine-all --repo-type dataset --local-dir ./data/mosaic-combine-all
```

**Option C: Using git-lfs**
```bash
# Install git-lfs first
git lfs install

# Clone the dataset
git clone https://huggingface.co/datasets/malaysia-ai/mosaic-combine-all ./data/mosaic-combine-all
```

**Note**: The MosaicML dataset is large (>100GB). Ensure you have sufficient disk space and a stable internet connection.

## 🏃 Quick Start

### 1. Baseline Evaluation (Model 1)

Evaluate the original Qwen model with MaLLaM tokenizer:

```bash
python scripts/model1_baseline_eval.py \
    --model Qwen/Qwen2-0.5B \
    --use-mallam-tokenizer \
    --output-dir results/baseline
```

### 2. Reset Weights Training (Model 2)

Train Qwen from scratch:

```bash
python scripts/model2_reset_weights_train.py \
    --model Qwen/Qwen2-0.5B \
    --batch-size 24 \
    --learning-rate 1e-4 \
    --total-steps 100000 \
    --use-deepspeed \
    --use-wandb
```

### 3. Continued Training (Model 3)

Continue training from pretrained weights:

```bash
python scripts/model3_continued_train.py \
    --model Qwen/Qwen2-0.5B \
    --batch-size 24 \
    --learning-rate 5e-5 \
    --total-steps 50000 \
    --freeze-early-layers \
    --use-deepspeed \
    --use-wandb
```

## 📁 Project Structure

```
qwen-mallam-replication/
├── configs/                 # Configuration files
│   ├── base_config.yaml    # Main configuration
│   └── deepspeed_zero3.json # DeepSpeed settings
├── data/                    # Data loading modules
│   └── data_loader.py      # MosaicML streaming loader
├── models/                  # Model utilities
│   └── tokenizer_utils.py  # MaLLaM tokenizer integration
├── scripts/                 # Training scripts
│   ├── model1_baseline_eval.py
│   ├── model2_reset_weights_train.py
│   └── model3_continued_train.py
├── evaluation/              # Evaluation modules
│   └── malaymmlu_eval.py   # MalayMMLU benchmark
├── deployment/              # Deployment scripts
│   └── deploy_manager.py   # FTP/B200s deployment
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🎓 Training Models

### Model 2: Training from Scratch

For full pretraining with reset weights:

```bash
# Using configuration file
python scripts/model2_reset_weights_train.py \
    --config configs/base_config.yaml

# Or with command-line arguments
python scripts/model2_reset_weights_train.py \
    --model Qwen/Qwen2-1.5B \
    --batch-size 24 \
    --gradient-accumulation-steps 4 \
    --learning-rate 1e-4 \
    --warmup-steps 2000 \
    --total-steps 100000 \
    --max-seq-length 4096 \
    --use-deepspeed \
    --use-wandb \
    --wandb-project qwen-mallam-reset
```

### Model 3: Continued Training

For continued training with careful optimization:

```bash
python scripts/model3_continued_train.py \
    --model Qwen/Qwen2-1.5B \
    --batch-size 24 \
    --learning-rate 5e-5 \
    --warmup-steps 2000 \
    --total-steps 50000 \
    --freeze-early-layers \
    --num-layers-to-freeze 4 \
    --unfreeze-step 5000 \
    --use-layer-wise-lr \
    --use-deepspeed \
    --use-wandb
```

### Resume from Checkpoint

To resume interrupted training:

```bash
python scripts/model2_reset_weights_train.py \
    --resume checkpoints/checkpoint-50000 \
    --total-steps 100000
```

## 📊 Evaluation

### MalayMMLU Benchmark

Run comprehensive evaluation:

```bash
python evaluation/run_malaymmlu.py \
    --model-path models/final \
    --num-shots 0 \
    --batch-size 8 \
    --output-dir results/malaymmlu
```

### Compare Models

Compare all three models:

```bash
python evaluation/compare_models.py \
    --baseline results/baseline/results.json \
    --reset results/reset/results.json \
    --continued results/continued/results.json \
    --output results/comparison.csv
```

## 🚢 Deployment

### Deploy to FTP Server

```bash
python deployment/deploy_manager.py \
    --config deployment/config.yaml \
    --model models/final \
    --type ftp \
    --name qwen-mallam-v1
```

### Deploy to B200s Server

```bash
python deployment/deploy_manager.py \
    --config deployment/config.yaml \
    --model models/final \
    --type b200s \
    --start-training \
    --script scripts/model3_continued_train.py \
    --training-config configs/base_config.yaml
```

### Environment Variables

Set deployment credentials:

```bash
export FTP_HOST=your.ftp.server
export FTP_USERNAME=username
export FTP_PASSWORD=password
export SSH_HOST=b200s.server
export SSH_USERNAME=username
export SSH_KEY_FILE=~/.ssh/id_rsa
```

## ⚙️ Configuration

### Main Configuration (configs/base_config.yaml)

Key parameters to adjust:

```yaml
model:
  base_model: "Qwen/Qwen2-1.5B"  # Model size
  
data:
  max_seq_length: 4096  # Context length
  batch_size: 24        # Batch size per GPU
  
training:
  learning_rate: 1.0e-4
  warmup_steps: 2000
  total_steps: 100000
  
deepspeed:
  stage: 3  # ZeRO optimization stage
```

### DeepSpeed Configuration

For multi-GPU training, adjust `configs/deepspeed_zero3.json`:

```json
{
  "train_batch_size": 96,  # Total batch size (24 * 4 GPUs)
  "gradient_accumulation_steps": 4
}
```

## 📚 Datasets

### Primary Dataset (MosaicML Format)

- **mosaic-combine-all**: 90B tokens combined dataset
  - Dedup text: 31.7B tokens
  - StarCoder: 41B tokens
  - MADLAD-400 MS: 15B tokens
  - Instructions: 1.6B tokens
  - Extra dedup: 1.1B tokens

### Instruction Datasets

The project uses 20+ translated instruction datasets from Mesolitica, including:
- Code generation (Glaive, Python, SQL)
- Mathematics (MetaMathQA, MathInstruct)
- General instructions (WizardLM, UltraChat)
- Malaysian-specific (Rumi-Jawi, Tatabahasa)

### Data Preprocessing

Following MaLLaM approach:
- 95% deduplication threshold
- Max 6 consecutive newlines
- HTML error text removal
- 4096 context length

## 📈 Results

### Expected Performance

Based on MaLLaM methodology:

| Model | MalayMMLU Score | Perplexity | Training Time |
|-------|-----------------|------------|---------------|
| Baseline | ~45% | ~15.0 | N/A |
| Reset Weights | ~55% | ~12.0 | ~7 days |
| Continued | ~65% | ~10.0 | ~3 days |

### Monitoring

Track training progress with WandB:

```bash
wandb login
# View dashboard at https://wandb.ai/your-entity/qwen-mallam
```

## 🔧 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size
   - Enable gradient checkpointing
   - Use DeepSpeed ZeRO-3

2. **MosaicML Dataset Loading Error**
   ```bash
   pip install --upgrade mosaicml-streaming
   ```

3. **Loss Spikes During Training**
   - Lower learning rate
   - Increase warmup steps
   - Check for data quality issues

4. **Tokenizer Mismatch**
   - Ensure MaLLaM tokenizer is properly loaded
   - Verify vocabulary size matches model config

### GPU Memory Requirements

| Model | Batch Size | Memory Required |
|-------|------------|-----------------|
| Qwen2-0.5B | 24 | ~20GB |
| Qwen2-0.5B | 48 | ~35GB |
| Qwen2-1.5B | 24 | ~40GB |
| Qwen2-1.5B | 48 | ~70GB |

## 📝 Citation

If you use this implementation, please cite:

```bibtex
@software{qwen_mallam_replication,
  title = {Qwen-MaLLaM Replication: Malaysian Language Model Training},
  year = {2024},
  url = {https://github.com/yourusername/qwen-mallam-replication}
}
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- MaLLaM team for the original methodology
- Mesolitica for Malaysian datasets
- Qwen team for base models
- MosaicML for streaming infrastructure

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Contact: your.email@example.com

---

**Note**: This is a research implementation. Production deployment requires additional optimization and testing.