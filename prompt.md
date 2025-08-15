# Claude Code Prompt for Opus 4: Qwen MaLLaM Replication Project

## Project Overview

I need you to create a complete implementation for training three Qwen small models following the MaLLaM approach for Malaysian language model development. This involves implementing a 3-model training strategy with comprehensive benchmarking against MalayMMLU.

## Required Implementation Components

### 1. Project Structure Setup
Create a well-organized project structure with the following components:

```
qwen-mallam-replication/
├── configs/
├── data/
├── models/
├── scripts/
├── evaluation/
├── deployment/
├── requirements.txt
└── README.md
```

### 2. Core Training Scripts

**Model 1: Baseline Qwen**
- Script to load and prepare original Qwen model for evaluation
- Tokenizer adaptation to MaLLaM's BPE tokenizer (`malaysia-ai/bpe-tokenizer`)
- Direct benchmarking capabilities

**Model 2: Reset Weights Training**
- Script to initialize Qwen architecture with random weights
- Full pretraining pipeline using Mesolitica datasets
- DeepSpeed ZeRO-3 integration for memory efficiency

**Model 3: Continued Training**
- Script for continued training from Qwen pretrained weights
- Careful learning rate scheduling for stability
- Dataset integration with proper preprocessing

### 3. Dataset Integration & MosaicML Streaming

**Critical Implementation Note**: The main dataset uses MosaicML's streaming format (.mds shards), not standard HuggingFace datasets format.

**Required Dependencies:**
```bash
pip install mosaicml-streaming
```

**Dataset Loading Pattern:**
```python
from streaming import LocalDataset
import numpy as np
from streaming.base.format.mds.encodings import Encoding, _encodings

class UInt16(Encoding):
    def encode(self, obj) -> bytes:
        return obj.tobytes()
    def decode(self, data: bytes):
        return np.frombuffer(data, np.uint16)

_encodings['uint16'] = UInt16
dataset = LocalDataset('mosaic-combine-all')
```

Implement data loading for these key MaLLaM datasets:

**Primary Dataset (MosaicML Streaming Format):**
- `malaysia-ai/mosaic-combine-all` (90B tokens in MosaicML streaming format)
  - This is compressed/sharded format, requires MosaicML streaming library
  - Contains all 5 dataset components combined:
    1. Dedup text dataset (31.7B tokens)
    2. StarCoder filtered (41B tokens) 
    3. MADLAD-400 MS (15B tokens)
    4. Instructions dataset (1.6B tokens)
    5. Extra dedup dataset (1.1B tokens)

**Alternative Individual Datasets** (if streaming format issues):
- `malaysia-ai/mosaic-dedup-text-dataset`
- `malaysia-ai/mosaic-starcoder`
- `malaysia-ai/mosaic-madlad-400-ms`
- `malaysia-ai/mosaic-instructions`
- `malaysia-ai/mosaic-extra`

**Instruction Datasets from Mesolitica:**
- `mesolitica/translated-glaive-code-assistant-v2`
- `mesolitica/translated-sql-create-context`
- `mesolitica/translated-MetaMathQA`
- `mesolitica/translated-competition_math`
- `mesolitica/translated-MathInstruct`
- `mesolitica/translated-math_qa`
- `mesolitica/translated-mini-math23k-v1`
- `mesolitica/translated-WizardLM_evol_instruct_V2_196k`
- `mesolitica/translated-unnatural_code_instructions_20M`
- `mesolitica/translated-code-context`
- `mesolitica/translated-python-evol-instruct-51k`
- `mesolitica/dependency-parsing-instructions`
- `mesolitica/constituency-parsing-instructions`
- `mesolitica/kesalahan-tatabahasa-choice`
- `mesolitica/ms-wikipedia-choice`
- `mesolitica/dewanbahasa-jdbp-choice`
- `mesolitica/majalahsains-choice`
- `mesolitica/rumi-jawi-instructions`
- `mesolitica/ayat-aktif-pasif-instructions`
- `mesolitica/maksud-instructions`
- `mesolitica/google-translate-camel-ai`
- `mesolitica/chatgpt4-synthetic-kertas1`
- `mesolitica/malaysian-ultrachat`

**Additional Datasets:**
- `aisyahhrazak/crawl-soalan` (Malaysian exam questions)
- `allenai/MADLAD-400` (MS subset)

### 4. Training Configuration

Implement training with these specifications (following MaLLaM approach):
- Learning Rate: 1e-4 with 2000 warmup steps
- WarmupDecayLR scheduler from DeepSpeed
- AdamW optimizer with 0.1 decay rate
- DeepSpeed ZeRO Stage 3
- Batch size: 24 (adjustable)
- Context length: 4096
- bfloat16 precision
- Gradient checkpointing enabled

### 5. Benchmarking System

**MalayMMLU Evaluation:**
- Complete evaluation pipeline for all three models
- Automated scoring and comparison
- Results logging and visualization

**Additional Benchmarks:**
- Include comparison with existing Malaysian LLMs
- Token efficiency analysis
- Perplexity evaluation on validation sets

### 6. Deployment & FTP Integration

**FTP Upload Scripts:**
- Automated deployment to B200s server
- Model checkpoint management
- Results synchronization
- Log file transfers

**Server Setup Scripts:**
- Environment preparation
- Dependency installation
- GPU optimization configurations

### 7. Monitoring & Logging

**WandB Integration:**
- Training metrics tracking
- Loss curves and learning rate scheduling
- GPU utilization monitoring
- Model comparison dashboards

**Error Handling:**
- Checkpoint recovery mechanisms
- Training interruption handling
- GPU failure recovery (as mentioned in MaLLaM docs)

### 8. Tokenizer Integration

**MaLLaM BPE Tokenizer Setup:**
- Load `malaysia-ai/bpe-tokenizer`
- Implement embedding resizing for Qwen models
- Token efficiency validation
- Support for Malaysian languages (Malay, Mandarin, Tamil, Jawi, English, Arabic)

### 9. Specific Implementation Requirements

**Model Architecture Adaptations:**
- Qwen2-0.5B or Qwen2-1.5B as base architectures
- Proper weight initialization for reset model
- Tokenizer embedding compatibility

**Data Processing:**
- Implement the MaLLaM preprocessing approach:
  - 95% deduplication threshold
  - Max 6 consecutive `\n`, `\r` characters
  - HTML error text removal
- 4096 context length tokenization

**Training Pipeline:**
- Support for multi-GPU training (B200s compatibility)
- Automatic batch size adjustment based on available memory
- Loss spike detection and recovery (as implemented in MaLLaM)

### 10. Evaluation Metrics & Reporting

**Automated Evaluation:**
- MalayMMLU task evaluation for all models
- Performance comparison tables
- Statistical significance testing
- Token efficiency analysis

**Reporting System:**
- Training progress reports
- Model performance summaries
- Resource utilization statistics
- Cost analysis (training time, GPU hours)

## Technical Specifications

**Target Models:**
- Qwen2-0.5B and/or Qwen2-1.5B
- MaLLaM BPE tokenizer integration
- Malaysian language optimization

**Hardware Requirements:**
- B200s server compatibility
- Multi-GPU support
- Memory-efficient training with DeepSpeed

**Data Requirements:**
- ~500GB storage for datasets and models
- Efficient data loading with streaming support
- Preprocessing pipeline optimization

## Deliverables Expected

1. **Complete training pipeline** for all three model strategies
2. **Comprehensive benchmarking system** with MalayMMLU integration
3. **FTP deployment scripts** for B200s server
4. **Monitoring and logging system** with WandB integration
5. **Documentation** with setup and execution instructions
6. **Error handling and recovery mechanisms**
7. **Results analysis and comparison tools**

## Additional Context

This project replicates the MaLLaM approach but uses Qwen small models instead of Mistral architecture. The goal is to understand the effectiveness of different training strategies (baseline, reset weights, continued training) on Malaysian language tasks using the comprehensive Mesolitica dataset collection.

Please ensure all scripts are production-ready, well-documented, and include proper error handling. The implementation should be scalable and suitable for research experimentation with different model sizes and configurations.

**Key Success Criteria:**
1. All three models train successfully
2. MalayMMLU benchmarking produces reliable comparisons
3. Implementation scales to larger models if needed
4. Results are reproducible and well-documented
5. FTP deployment works seamlessly with B200s server

Please implement this as a complete, ready-to-deploy solution with clear documentation and execution instructions.