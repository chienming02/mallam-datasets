"""
Tokenizer utilities for MaLLaM BPE tokenizer integration with Qwen models
"""

import torch
from typing import Optional, Dict, Any
from transformers import (
    AutoTokenizer, 
    PreTrainedTokenizer,
    PreTrainedModel,
    AutoModelForCausalLM
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MaLLaMTokenizer:
    """
    Wrapper for MaLLaM BPE tokenizer with Qwen model compatibility
    """
    
    MALLAM_TOKENIZER = "malaysia-ai/bpe-tokenizer"
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize MaLLaM tokenizer
        
        Args:
            cache_dir: Directory for caching tokenizer files
        """
        self.cache_dir = cache_dir
        self.tokenizer = self.load_tokenizer()
        
    def load_tokenizer(self) -> PreTrainedTokenizer:
        """Load the MaLLaM BPE tokenizer"""
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.MALLAM_TOKENIZER,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            # Set special tokens if not already set
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            if tokenizer.bos_token is None:
                tokenizer.bos_token = tokenizer.eos_token
                
            logger.info(f"Loaded MaLLaM tokenizer with vocab size: {len(tokenizer)}")
            return tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load MaLLaM tokenizer: {e}")
            raise
    
    def resize_model_embeddings(
        self, 
        model: PreTrainedModel,
        pad_to_multiple_of: Optional[int] = 64
    ) -> PreTrainedModel:
        """
        Resize model embeddings to match tokenizer vocabulary
        
        Args:
            model: The model to resize
            pad_to_multiple_of: Pad vocab size to multiple of this for efficiency
            
        Returns:
            Model with resized embeddings
        """
        vocab_size = len(self.tokenizer)
        
        # Pad to multiple for efficiency
        if pad_to_multiple_of:
            vocab_size = ((vocab_size + pad_to_multiple_of - 1) // 
                         pad_to_multiple_of) * pad_to_multiple_of
        
        # Resize embeddings
        model.resize_token_embeddings(vocab_size)
        
        # Update config
        model.config.vocab_size = vocab_size
        model.config.pad_token_id = self.tokenizer.pad_token_id
        model.config.bos_token_id = self.tokenizer.bos_token_id
        model.config.eos_token_id = self.tokenizer.eos_token_id
        
        logger.info(f"Resized model embeddings to {vocab_size}")
        return model
    
    def prepare_qwen_model(
        self,
        model_name: str = "Qwen/Qwen2-0.5B",
        reset_weights: bool = False
    ) -> PreTrainedModel:
        """
        Prepare Qwen model with MaLLaM tokenizer
        
        Args:
            model_name: Name of the Qwen model to load
            reset_weights: Whether to reset model weights (for training from scratch)
            
        Returns:
            Prepared model
        """
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        # Resize embeddings to match tokenizer
        model = self.resize_model_embeddings(model)
        
        # Reset weights if requested (for Model 2)
        if reset_weights:
            logger.info("Resetting model weights for training from scratch")
            model.apply(self._init_weights)
        
        return model
    
    @staticmethod
    def _init_weights(module):
        """Initialize weights for training from scratch"""
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, torch.nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def tokenize_for_training(
        self,
        text: str,
        max_length: int = 4096,
        return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        """
        Tokenize text for training
        
        Args:
            text: Input text
            max_length: Maximum sequence length
            return_tensors: Return type ("pt" for PyTorch tensors)
            
        Returns:
            Tokenized inputs
        """
        # Tokenize with padding and truncation
        encoded = self.tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors=return_tensors
        )
        
        # Add labels for language modeling
        encoded["labels"] = encoded["input_ids"].clone()
        
        return encoded
    
    def decode(
        self,
        token_ids: torch.Tensor,
        skip_special_tokens: bool = True
    ) -> str:
        """
        Decode token IDs back to text
        
        Args:
            token_ids: Token IDs to decode
            skip_special_tokens: Whether to skip special tokens
            
        Returns:
            Decoded text
        """
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens
        )
    
    def save(self, save_directory: str):
        """Save tokenizer to directory"""
        self.tokenizer.save_pretrained(save_directory)
        logger.info(f"Saved tokenizer to {save_directory}")
    
    @classmethod
    def from_pretrained(cls, path: str, cache_dir: Optional[str] = None):
        """Load tokenizer from saved directory"""
        instance = cls(cache_dir=cache_dir)
        instance.tokenizer = AutoTokenizer.from_pretrained(
            path,
            cache_dir=cache_dir,
            trust_remote_code=True
        )
        return instance


class TokenizerConfig:
    """Configuration for tokenizer settings"""
    
    # Supported languages in MaLLaM
    LANGUAGES = [
        "malay",      # Bahasa Melayu
        "english",    # English
        "mandarin",   # 中文
        "tamil",      # தமிழ்
        "jawi",       # جاوي
        "arabic"      # العربية
    ]
    
    # Special tokens for different tasks
    TASK_TOKENS = {
        "translation": "<translate>",
        "summarization": "<summarize>",
        "qa": "<question>",
        "code": "<code>",
        "math": "<math>",
        "instruction": "<instruction>"
    }
    
    @classmethod
    def add_special_tokens(
        cls,
        tokenizer: PreTrainedTokenizer,
        model: Optional[PreTrainedModel] = None
    ):
        """
        Add special tokens for tasks
        
        Args:
            tokenizer: Tokenizer to update
            model: Model to resize if provided
        """
        special_tokens = {
            "additional_special_tokens": list(cls.TASK_TOKENS.values())
        }
        
        num_added = tokenizer.add_special_tokens(special_tokens)
        
        if model and num_added > 0:
            model.resize_token_embeddings(len(tokenizer))
            logger.info(f"Added {num_added} special tokens and resized model")
        
        return tokenizer, model


def validate_tokenizer_compatibility(
    tokenizer: PreTrainedTokenizer,
    sample_texts: list = None
) -> Dict[str, Any]:
    """
    Validate tokenizer for Malaysian language support
    
    Args:
        tokenizer: Tokenizer to validate
        sample_texts: Sample texts to test (uses defaults if None)
        
    Returns:
        Validation results
    """
    if sample_texts is None:
        sample_texts = [
            "Selamat pagi, apa khabar?",  # Malay
            "Hello, how are you?",         # English
            "你好，你好吗？",                # Mandarin
            "வணக்கம், எப்படி இருக்கிறீர்கள்?",  # Tamil
            "صباح الخير",                   # Arabic
            "def hello_world():\n    print('Hello')"  # Code
        ]
    
    results = {
        "vocab_size": len(tokenizer),
        "samples": []
    }
    
    for text in sample_texts:
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        
        results["samples"].append({
            "original": text,
            "num_tokens": len(tokens),
            "decoded": decoded,
            "match": text == decoded
        })
    
    # Calculate statistics
    results["avg_tokens"] = sum(s["num_tokens"] for s in results["samples"]) / len(results["samples"])
    results["decode_accuracy"] = sum(s["match"] for s in results["samples"]) / len(results["samples"])
    
    return results


if __name__ == "__main__":
    # Test tokenizer integration
    logger.info("Testing MaLLaM tokenizer integration...")
    
    # Load tokenizer
    mallam_tokenizer = MaLLaMTokenizer()
    
    # Validate tokenizer
    validation_results = validate_tokenizer_compatibility(mallam_tokenizer.tokenizer)
    
    print("\nTokenizer Validation Results:")
    print(f"Vocabulary size: {validation_results['vocab_size']}")
    print(f"Average tokens per sample: {validation_results['avg_tokens']:.2f}")
    print(f"Decode accuracy: {validation_results['decode_accuracy']:.2%}")
    
    # Test with Qwen model
    print("\nTesting Qwen model integration...")
    model = mallam_tokenizer.prepare_qwen_model("Qwen/Qwen2-0.5B", reset_weights=False)
    print(f"Model embedding size: {model.get_input_embeddings().weight.shape}")
    
    # Test tokenization
    sample = "Ini adalah ujian tokenizer untuk model Qwen dengan MaLLaM."
    tokens = mallam_tokenizer.tokenize_for_training(sample, max_length=128)
    print(f"\nSample tokenization:")
    print(f"Input: {sample}")
    print(f"Token shape: {tokens['input_ids'].shape}")
    print(f"Decoded: {mallam_tokenizer.decode(tokens['input_ids'][0])}")