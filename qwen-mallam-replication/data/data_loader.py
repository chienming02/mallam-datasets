"""
Data loading module for MaLLaM datasets with MosaicML streaming support
"""

import os
import json
import random
from typing import Dict, List, Optional, Union, Iterator, Any
from dataclasses import dataclass
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset
from transformers import PreTrainedTokenizer

try:
    from streaming import LocalDataset, StreamingDataset
    from streaming.base.format.mds.encodings import Encoding, _encodings
    STREAMING_AVAILABLE = True
except ImportError:
    STREAMING_AVAILABLE = False
    print("Warning: MosaicML streaming not available. Install with: pip install mosaicml-streaming")

from datasets import load_dataset, concatenate_datasets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Custom encoding for uint16 support in MosaicML streaming
if STREAMING_AVAILABLE:
    class UInt16(Encoding):
        """Custom encoding for uint16 data type"""
        def encode(self, obj) -> bytes:
            return obj.tobytes()
        
        def decode(self, data: bytes):
            return np.frombuffer(data, np.uint16)
    
    # Register the custom encoding
    _encodings['uint16'] = UInt16


@dataclass
class DataConfig:
    """Configuration for data loading"""
    max_seq_length: int = 4096
    batch_size: int = 24
    num_workers: int = 4
    shuffle: bool = True
    seed: int = 42
    cache_dir: Optional[str] = "./cache"
    streaming: bool = True
    preprocessing_num_workers: int = 4
    

class MaLLaMDataset(IterableDataset):
    """
    Main dataset class for MaLLaM training with MosaicML streaming support
    """
    
    # Primary MosaicML streaming dataset
    MOSAIC_COMBINED = "malaysia-ai/mosaic-combine-all"
    
    # Individual datasets (fallback if streaming fails)
    MOSAIC_DATASETS = {
        "dedup": "malaysia-ai/mosaic-dedup-text-dataset",
        "starcoder": "malaysia-ai/mosaic-starcoder",
        "madlad": "malaysia-ai/mosaic-madlad-400-ms",
        "instructions": "malaysia-ai/mosaic-instructions",
        "extra": "malaysia-ai/mosaic-extra"
    }
    
    # Mesolitica instruction datasets
    INSTRUCTION_DATASETS = [
        "mesolitica/translated-glaive-code-assistant-v2",
        "mesolitica/translated-sql-create-context",
        "mesolitica/translated-MetaMathQA",
        "mesolitica/translated-competition_math",
        "mesolitica/translated-MathInstruct",
        "mesolitica/translated-math_qa",
        "mesolitica/translated-mini-math23k-v1",
        "mesolitica/translated-WizardLM_evol_instruct_V2_196k",
        "mesolitica/translated-unnatural_code_instructions_20M",
        "mesolitica/translated-code-context",
        "mesolitica/translated-python-evol-instruct-51k",
        "mesolitica/dependency-parsing-instructions",
        "mesolitica/constituency-parsing-instructions",
        "mesolitica/kesalahan-tatabahasa-choice",
        "mesolitica/ms-wikipedia-choice",
        "mesolitica/dewanbahasa-jdbp-choice",
        "mesolitica/majalahsains-choice",
        "mesolitica/rumi-jawi-instructions",
        "mesolitica/ayat-aktif-pasif-instructions",
        "mesolitica/maksud-instructions",
        "mesolitica/google-translate-camel-ai",
        "mesolitica/chatgpt4-synthetic-kertas1",
        "mesolitica/malaysian-ultrachat"
    ]
    
    def __init__(
        self, 
        tokenizer: PreTrainedTokenizer,
        config: DataConfig,
        dataset_type: str = "pretrain",  # "pretrain" or "instruction"
        use_streaming: bool = True,
        local_dataset_path: Optional[str] = None
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.dataset_type = dataset_type
        self.use_streaming = use_streaming and STREAMING_AVAILABLE
        self.local_dataset_path = local_dataset_path
        
        # Initialize dataset based on type
        if self.use_streaming and local_dataset_path:
            self._init_streaming_dataset()
        else:
            self._init_huggingface_dataset()
    
    def _init_streaming_dataset(self):
        """Initialize MosaicML streaming dataset"""
        if not STREAMING_AVAILABLE:
            raise ImportError("MosaicML streaming not available")
        
        try:
            # Use LocalDataset for local MDS files
            self.dataset = LocalDataset(
                local=self.local_dataset_path,
                shuffle=self.config.shuffle,
                seed=self.config.seed
            )
            logger.info(f"Loaded streaming dataset from {self.local_dataset_path}")
        except Exception as e:
            logger.error(f"Failed to load streaming dataset: {e}")
            logger.info("Falling back to HuggingFace datasets")
            self._init_huggingface_dataset()
    
    def _init_huggingface_dataset(self):
        """Initialize HuggingFace datasets as fallback"""
        datasets_to_load = []
        
        if self.dataset_type == "pretrain":
            # Load individual mosaic datasets
            for name, dataset_id in self.MOSAIC_DATASETS.items():
                try:
                    ds = load_dataset(
                        dataset_id, 
                        cache_dir=self.config.cache_dir,
                        streaming=True
                    )
                    datasets_to_load.append(ds['train'])
                    logger.info(f"Loaded {dataset_id}")
                except Exception as e:
                    logger.warning(f"Failed to load {dataset_id}: {e}")
        
        elif self.dataset_type == "instruction":
            # Load instruction datasets
            for dataset_id in self.INSTRUCTION_DATASETS[:5]:  # Start with first 5 for testing
                try:
                    ds = load_dataset(
                        dataset_id,
                        cache_dir=self.config.cache_dir,
                        streaming=True
                    )
                    datasets_to_load.append(ds['train'])
                    logger.info(f"Loaded {dataset_id}")
                except Exception as e:
                    logger.warning(f"Failed to load {dataset_id}: {e}")
        
        if datasets_to_load:
            # Combine all datasets
            from itertools import chain
            self.dataset = chain(*datasets_to_load)
        else:
            raise ValueError("No datasets could be loaded")
    
    def preprocess_text(self, text: str) -> str:
        """
        Apply MaLLaM preprocessing:
        - Max 6 consecutive newlines/returns
        - Remove HTML error text
        """
        # Limit consecutive newlines
        import re
        text = re.sub(r'[\n\r]{7,}', '\n' * 6, text)
        
        # Remove common HTML error patterns
        error_patterns = [
            r'<html>.*?error.*?</html>',
            r'404.*?not found',
            r'403.*?forbidden'
        ]
        for pattern in error_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
        
        return text.strip()
    
    def tokenize_function(self, examples: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Tokenize text with proper padding and truncation"""
        if isinstance(examples, dict):
            # Handle batch processing
            if 'text' in examples:
                texts = examples['text']
            elif 'content' in examples:
                texts = examples['content']
            else:
                # Try to find text field
                text_key = next((k for k in examples.keys() if 'text' in k.lower()), None)
                if text_key:
                    texts = examples[text_key]
                else:
                    texts = str(examples)
            
            # Preprocess texts
            if isinstance(texts, list):
                texts = [self.preprocess_text(t) for t in texts]
            else:
                texts = self.preprocess_text(texts)
        else:
            texts = self.preprocess_text(str(examples))
        
        # Tokenize
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding='max_length',
            max_length=self.config.max_seq_length,
            return_tensors='pt'
        )
        
        # Add labels for language modeling
        tokenized['labels'] = tokenized['input_ids'].clone()
        
        return tokenized
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate through the dataset"""
        if self.use_streaming and hasattr(self, 'dataset'):
            # MosaicML streaming iteration
            for sample in self.dataset:
                try:
                    # Extract text from sample
                    if 'tokens' in sample:
                        # Already tokenized
                        tokens = sample['tokens']
                        if isinstance(tokens, np.ndarray):
                            tokens = torch.from_numpy(tokens).long()
                        yield {
                            'input_ids': tokens[:self.config.max_seq_length],
                            'labels': tokens[:self.config.max_seq_length]
                        }
                    else:
                        # Need to tokenize
                        tokenized = self.tokenize_function(sample)
                        yield tokenized
                except Exception as e:
                    logger.warning(f"Error processing sample: {e}")
                    continue
        else:
            # HuggingFace datasets iteration
            for sample in self.dataset:
                try:
                    tokenized = self.tokenize_function(sample)
                    yield tokenized
                except Exception as e:
                    logger.warning(f"Error processing sample: {e}")
                    continue


class DataCollator:
    """Custom data collator for language modeling"""
    
    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int = 4096):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Collate batch of samples"""
        # Stack tensors
        input_ids = torch.stack([item['input_ids'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        
        # Create attention mask
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def create_dataloader(
    tokenizer: PreTrainedTokenizer,
    config: DataConfig,
    dataset_type: str = "pretrain",
    local_dataset_path: Optional[str] = None
) -> DataLoader:
    """
    Create a DataLoader for MaLLaM training
    
    Args:
        tokenizer: Tokenizer to use
        config: Data configuration
        dataset_type: "pretrain" or "instruction"
        local_dataset_path: Path to local MDS files if available
    
    Returns:
        DataLoader instance
    """
    dataset = MaLLaMDataset(
        tokenizer=tokenizer,
        config=config,
        dataset_type=dataset_type,
        use_streaming=config.streaming,
        local_dataset_path=local_dataset_path
    )
    
    collator = DataCollator(tokenizer, config.max_seq_length)
    
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        collate_fn=collator,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available()
    )


def download_mosaic_dataset(output_dir: str = "./mosaic-combine-all"):
    """
    Download and prepare the MosaicML streaming dataset
    
    Note: The malaysia-ai/mosaic-combine-all dataset needs to be downloaded
    from HuggingFace Hub first using git-lfs or the datasets library.
    """
    if not STREAMING_AVAILABLE:
        raise ImportError("MosaicML streaming required. Install with: pip install mosaicml-streaming")
    
    import subprocess
    from pathlib import Path
    
    output_path = Path(output_dir)
    
    # Check if already downloaded
    if output_path.exists() and (output_path / "index.json").exists():
        logger.info(f"Dataset already exists at {output_dir}")
        return output_dir
    
    logger.info(f"Downloading MosaicML dataset to {output_dir}")
    
    # Method 1: Try using huggingface-cli
    try:
        cmd = [
            "huggingface-cli", "download",
            "malaysia-ai/mosaic-combine-all",
            "--repo-type", "dataset",
            "--local-dir", output_dir
        ]
        subprocess.run(cmd, check=True)
        logger.info(f"Dataset downloaded to {output_dir}")
        return output_dir
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("huggingface-cli not found or download failed")
    
    # Method 2: Try git clone with git-lfs
    try:
        logger.info("Attempting to clone with git-lfs...")
        cmd = [
            "git", "clone",
            "https://huggingface.co/datasets/malaysia-ai/mosaic-combine-all",
            output_dir
        ]
        subprocess.run(cmd, check=True)
        logger.info(f"Dataset cloned to {output_dir}")
        return output_dir
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("Git clone failed")
    
    # Method 3: Manual download instructions
    logger.error(
        "\nAutomatic download failed. Please download the dataset manually:\n"
        "1. Install huggingface-cli: pip install huggingface-hub\n"
        "2. Run: huggingface-cli download malaysia-ai/mosaic-combine-all --repo-type dataset --local-dir ./mosaic-combine-all\n"
        "   OR\n"
        "3. Clone with git-lfs:\n"
        "   git lfs install\n"
        "   git clone https://huggingface.co/datasets/malaysia-ai/mosaic-combine-all\n"
    )
    
    raise RuntimeError("Unable to download dataset automatically. See instructions above.")


if __name__ == "__main__":
    # Test data loading
    from transformers import AutoTokenizer
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("malaysia-ai/bpe-tokenizer")
    
    # Create config
    config = DataConfig(
        max_seq_length=2048,
        batch_size=4,
        streaming=False  # Use HuggingFace for testing
    )
    
    # Create dataloader
    dataloader = create_dataloader(
        tokenizer=tokenizer,
        config=config,
        dataset_type="instruction"
    )
    
    # Test iteration
    for i, batch in enumerate(dataloader):
        print(f"Batch {i}: {batch['input_ids'].shape}")
        if i >= 2:
            break