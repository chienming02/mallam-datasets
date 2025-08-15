# Understanding the Three Training Strategies: A Deep Dive

## Table of Contents
- [Overview](#overview)
- [Model 1: Baseline Evaluation](#model-1-baseline-evaluation)
- [Model 2: Reset Weights Training](#model-2-reset-weights-training)
- [Model 3: Continued Training](#model-3-continued-training)
- [Comparison & When to Use Each](#comparison--when-to-use-each)
- [Technical Implementation Details](#technical-implementation-details)

## Overview

This document explains the three different training strategies used in the Qwen-MaLLaM project, their underlying mechanisms, and their effects on model performance. Understanding these approaches is crucial for selecting the right strategy for your use case.

```mermaid
graph LR
    A[Pretrained Qwen] --> B[Model 1: Baseline]
    A --> C[Model 2: Reset Weights]
    A --> D[Model 3: Continued Training]
    B --> E[Direct Evaluation]
    C --> F[Train from Scratch]
    D --> G[Fine-tune]
```

## Model 1: Baseline Evaluation

### What It Is
The baseline model takes a pretrained Qwen model and adapts only the tokenizer to use MaLLaM's BPE tokenizer for Malaysian languages. No training occurs - this is purely an evaluation strategy.

### How It Works

```python
# Simplified process
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
tokenizer = AutoTokenizer.from_pretrained("malaysia-ai/bpe-tokenizer")

# Resize embeddings to match new tokenizer vocabulary
model.resize_token_embeddings(len(tokenizer))

# Direct evaluation - no training
results = evaluate(model, test_data)
```

### What Happens Internally

1. **Embedding Layer Adjustment**: 
   - Original Qwen has ~150k tokens
   - MaLLaM tokenizer might have ~64k tokens
   - Embedding matrix is resized (truncated or expanded)
   - New tokens get random initialization

2. **Knowledge Transfer**:
   - Model retains all learned patterns from original training
   - But tokenization is now different
   - Some knowledge is lost due to vocabulary mismatch

### Why Use This Approach

**Advantages:**
- Zero training cost
- Immediate results
- Good baseline for comparison
- Retains general language understanding

**Disadvantages:**
- Tokenizer mismatch causes suboptimal performance
- Not optimized for Malaysian languages
- May struggle with local context and idioms

### Expected Behavior

```
Original: "Selamat pagi" → ["Sel", "amat", " pag", "i"] (4 tokens)
MaLLaM:   "Selamat pagi" → ["Selamat", " pagi"] (2 tokens)
```

The model has never seen these new token combinations during training, leading to degraded performance.

## Model 2: Reset Weights Training

### What It Is
This approach takes the Qwen architecture but completely resets all weights to random values, then trains from scratch on Malaysian data. It's like building a new model using Qwen's blueprint.

### How It Works

```python
# Simplified process
# 1. Load only the architecture configuration
config = AutoConfig.from_pretrained("Qwen/Qwen2-0.5B")

# 2. Create model with random weights
model = AutoModelForCausalLM.from_config(config)

# 3. Initialize weights properly
def init_weights(module):
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)

model.apply(init_weights)

# 4. Train from scratch
train(model, malaysian_data, steps=100000)
```

### What Happens Internally

1. **Weight Initialization**:
   ```python
   # Before: Pretrained weights
   layer.weight = [[0.23, -0.45, 0.67, ...],  # Learned patterns
                   [0.12, 0.89, -0.34, ...],
                   ...]
   
   # After reset: Random initialization
   layer.weight = [[0.01, -0.02, 0.01, ...],  # Random noise
                   [0.02, -0.01, 0.02, ...],
                   ...]
   ```

2. **Learning Process**:
   - Stage 1 (0-10k steps): Learn basic token relationships
   - Stage 2 (10k-30k steps): Learn grammar and syntax
   - Stage 3 (30k-70k steps): Learn semantic meanings
   - Stage 4 (70k-100k steps): Learn complex patterns

3. **Architecture Remains**:
   - Number of layers: Same (e.g., 24 layers)
   - Hidden size: Same (e.g., 2048)
   - Attention heads: Same (e.g., 16)
   - Only the learned parameters change

### Why Reset Weights?

**Scientific Rationale:**
1. **Clean Slate**: No interference from English-centric pretraining
2. **Optimal Tokenization**: Model learns with Malaysian tokenizer from start
3. **Cultural Alignment**: Learns Malaysian context without Western bias
4. **Research Purpose**: Understand what the architecture alone contributes

**Mathematical Perspective:**
```
Loss_baseline = Loss_pretrained + Loss_tokenizer_mismatch
Loss_reset = Loss_from_scratch (potentially lower after convergence)
```

### Training Dynamics

```python
# Typical loss progression
Step 0:     Loss = 11.5 (random predictions)
Step 1000:  Loss = 8.2  (learning token frequencies)
Step 10000: Loss = 4.5  (learning basic patterns)
Step 50000: Loss = 2.8  (learning complex patterns)
Step 100000: Loss = 2.1 (converged)
```

### Expected Behavior

**Early Training (< 10k steps):**
- Gibberish output
- No grammatical structure
- Random token generation

**Mid Training (10k-50k steps):**
- Basic word formation
- Simple grammatical patterns
- Repetitive but coherent

**Late Training (> 50k steps):**
- Fluent language generation
- Complex reasoning emerging
- Malaysian-specific understanding

## Model 3: Continued Training

### What It Is
This approach starts with pretrained Qwen weights and continues training on Malaysian data. It's the most sophisticated strategy, carefully balancing retention of general knowledge with adaptation to new domains.

### How It Works

```python
# Simplified process
# 1. Load pretrained model
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")

# 2. Adapt tokenizer and resize embeddings
tokenizer = AutoTokenizer.from_pretrained("malaysia-ai/bpe-tokenizer")
model.resize_token_embeddings(len(tokenizer))

# 3. Implement careful training strategy
optimizer = AdamW(model.parameters(), lr=5e-5)  # Lower LR than pretraining

# 4. Optional: Freeze early layers initially
for i in range(4):  # Freeze first 4 layers
    for param in model.layers[i].parameters():
        param.requires_grad = False

# 5. Continue training
train(model, malaysian_data, steps=50000)
```

### What Happens Internally

1. **Knowledge Preservation**:
   ```python
   # Pretrained knowledge (English, general)
   knowledge_pretrained = {
       "grammar": 0.95,
       "world_knowledge": 0.90,
       "reasoning": 0.85
   }
   
   # After continued training
   knowledge_continued = {
       "grammar": 0.93,  # Slight degradation
       "world_knowledge": 0.88,  # Mostly retained
       "reasoning": 0.84,  # Preserved
       "malaysian_culture": 0.75,  # New knowledge
       "local_languages": 0.70  # New knowledge
   }
   ```

2. **Layer-wise Adaptation**:
   - **Early layers** (1-8): Retain basic features (sounds, characters)
   - **Middle layers** (9-16): Adapt grammatical patterns
   - **Late layers** (17-24): Learn new semantic meanings

3. **Gradient Flow**:
   ```python
   # Layer-wise learning rates (if enabled)
   layer_24_lr = 5e-5 * 1.00 = 5e-5    # Full learning
   layer_20_lr = 5e-5 * 0.95 = 4.75e-5 # Slightly reduced
   layer_16_lr = 5e-5 * 0.90 = 4.5e-5  # More reduced
   layer_4_lr  = 5e-5 * 0.70 = 3.5e-5  # Significantly reduced
   ```

### Advanced Techniques

#### 1. Catastrophic Forgetting Prevention

```python
# Problem: Model forgets English while learning Malaysian
# Solution: Mixed training data
dataset = combine([
    malaysian_data * 0.8,  # 80% Malaysian
    english_data * 0.2     # 20% English (retention)
])
```

#### 2. Learning Rate Scheduling

```python
def adaptive_lr(step):
    if step < 2000:  # Warmup
        return lr * (step / 2000)
    elif step < 10000:  # Full learning
        return lr
    else:  # Gradual decay
        return lr * 0.5 * (1 + cos(pi * (step - 10000) / 40000))
```

#### 3. Selective Layer Training

```python
# Training progression
Steps 0-5000:    Train only top 8 layers
Steps 5000-10000: Train top 16 layers  
Steps 10000+:     Train all layers

# This prevents disrupting fundamental language understanding
```

### Why Continued Training?

**Advantages:**
1. **Transfer Learning**: Leverages billions of tokens of pretraining
2. **Faster Convergence**: 50k steps vs 100k+ for reset weights
3. **Better Performance**: Usually achieves highest scores
4. **Stable Training**: Less likely to diverge

**Challenges:**
1. **Catastrophic Forgetting**: May lose original capabilities
2. **Learning Rate Sensitivity**: Too high destroys knowledge, too low doesn't adapt
3. **Distribution Shift**: Original training was English-heavy

### Effects on Model Behavior

**Before Continued Training:**
```
Input: "Apa khabar?"
Output: "What news?" (literal translation, awkward)
```

**After Continued Training:**
```
Input: "Apa khabar?"
Output: "Baik, terima kasih. Apa khabar anda?" (natural response)
```

## Comparison & When to Use Each

| Aspect | Model 1 (Baseline) | Model 2 (Reset) | Model 3 (Continued) |
|--------|-------------------|-----------------|---------------------|
| **Training Time** | 0 hours | ~7 days | ~3 days |
| **Training Cost** | $0 | ~$2000 | ~$800 |
| **Performance** | Moderate | Good | Best |
| **Malaysian Understanding** | Poor | Excellent | Very Good |
| **General Knowledge** | Excellent | Poor | Good |
| **Training Stability** | N/A | Unstable early | Stable |
| **Memory Required** | 20GB | 40GB+ | 40GB+ |

### Decision Tree

```
Do you need immediate results?
├─ Yes → Model 1 (Baseline)
└─ No → Do you have labeled Malaysian data?
    ├─ Limited (<10GB) → Model 3 (Continued)
    └─ Extensive (>100GB) → Do you need general knowledge?
        ├─ Yes → Model 3 (Continued)
        └─ No → Model 2 (Reset Weights)
```

## Technical Implementation Details

### Memory Optimization

```python
# Model 2 & 3: DeepSpeed ZeRO-3 configuration
deepspeed_config = {
    "zero_optimization": {
        "stage": 3,  # Partition parameters, gradients, and optimizer states
        "offload_param": {"device": "cpu"},  # Offload parameters to CPU
        "offload_optimizer": {"device": "cpu"},  # Offload optimizer to CPU
    }
}

# Memory calculation
# Original: 0.5B params * 4 bytes = 2GB
# With optimizer states: 2GB * 3 = 6GB  
# With gradients: 6GB + 2GB = 8GB
# With activations (batch=24): 8GB + 12GB = 20GB
# With ZeRO-3: 20GB / num_gpus
```

### Loss Spike Recovery

```python
# Model 2 specific: Handle training instability
class LossSpikeHandler:
    def __init__(self, threshold=2.0):
        self.loss_history = []
        self.threshold = threshold
    
    def check_spike(self, loss):
        if len(self.loss_history) > 20:
            avg = np.mean(self.loss_history[-20:])
            if loss > avg * self.threshold:
                return True  # Spike detected
        self.loss_history.append(loss)
        return False
    
    def recover(self, model, optimizer):
        # Option 1: Reduce learning rate
        for g in optimizer.param_groups:
            g['lr'] *= 0.5
        
        # Option 2: Reload last checkpoint
        # model.load_state_dict(last_checkpoint)
```

### Tokenizer Adaptation Effects

```python
# Vocabulary size changes
original_vocab = 151936  # Qwen original
mallam_vocab = 64000     # MaLLaM tokenizer

# Model 1: Truncate or expand embeddings
if mallam_vocab < original_vocab:
    # Keep first 64k embeddings
    model.embeddings = model.embeddings[:mallam_vocab]
else:
    # Add random embeddings
    new_embeddings = torch.randn(mallam_vocab - original_vocab, hidden_size)
    model.embeddings = torch.cat([model.embeddings, new_embeddings])

# Model 2: Fresh embeddings
model.embeddings = torch.randn(mallam_vocab, hidden_size) * 0.02

# Model 3: Smart initialization for new tokens
for i in range(original_vocab, mallam_vocab):
    # Initialize new tokens as average of similar tokens
    similar_tokens = find_similar(i, existing_tokens)
    model.embeddings[i] = model.embeddings[similar_tokens].mean(0)
```

## Practical Recommendations

### For Production Systems
- **Start with Model 1** for immediate deployment
- **Train Model 3** for best performance
- **Consider Model 2** only for research or complete domain shift

### For Research
- **Model 2** provides cleanest experimental setup
- Compare all three to understand contribution of:
  - Architecture (Model 2)
  - Pretraining (Model 1)
  - Adaptation (Model 3)

### For Limited Resources
- **Model 1** if you have <1 GPU day
- **Model 3** with LoRA/QLoRA for parameter efficiency
- **Avoid Model 2** unless you have 100+ GPU hours

## Conclusion

Each model serves a specific purpose in understanding and optimizing language models for Malaysian languages:

- **Model 1** shows baseline transfer capability
- **Model 2** demonstrates architecture potential with proper data
- **Model 3** achieves best practical performance through careful adaptation

The choice depends on your specific requirements for performance, training resources, and the balance between general and specialized knowledge.