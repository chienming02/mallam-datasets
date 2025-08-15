"""
Model 1: Baseline Qwen Evaluation Script
Evaluates original Qwen model with MaLLaM tokenizer on MalayMMLU benchmark
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig
)
from datasets import load_dataset
import logging

from models.tokenizer_utils import MaLLaMTokenizer
from evaluation.malaymmlu_eval import MalayMMLUEvaluator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BaselineQwenEvaluator:
    """
    Evaluator for baseline Qwen model with MaLLaM tokenizer
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-0.5B",
        use_mallam_tokenizer: bool = True,
        device: str = None,
        cache_dir: str = "./cache",
        output_dir: str = "./results/baseline"
    ):
        """
        Initialize baseline evaluator
        
        Args:
            model_name: Name of Qwen model to evaluate
            use_mallam_tokenizer: Whether to use MaLLaM tokenizer
            device: Device to use (auto-detect if None)
            cache_dir: Cache directory for models
            output_dir: Directory for results
        """
        self.model_name = model_name
        self.use_mallam_tokenizer = use_mallam_tokenizer
        self.cache_dir = cache_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self._load_model_and_tokenizer()
        
    def _load_model_and_tokenizer(self):
        """Load model and tokenizer"""
        logger.info(f"Loading model: {self.model_name}")
        
        if self.use_mallam_tokenizer:
            # Use MaLLaM tokenizer
            logger.info("Using MaLLaM BPE tokenizer")
            mallam = MaLLaMTokenizer(cache_dir=self.cache_dir)
            self.tokenizer = mallam.tokenizer
            
            # Load Qwen model and adapt to MaLLaM tokenizer
            self.model = mallam.prepare_qwen_model(
                model_name=self.model_name,
                reset_weights=False  # Keep original weights for baseline
            )
        else:
            # Use original Qwen tokenizer
            logger.info("Using original Qwen tokenizer")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            )
        
        # Move model to device
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.info(f"Model loaded with {self.model.num_parameters():,} parameters")
        
    def evaluate_perplexity(
        self,
        texts: List[str],
        batch_size: int = 8,
        max_length: int = 2048
    ) -> Dict[str, float]:
        """
        Evaluate perplexity on a list of texts
        
        Args:
            texts: List of texts to evaluate
            batch_size: Batch size for evaluation
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with perplexity metrics
        """
        logger.info(f"Evaluating perplexity on {len(texts)} texts")
        
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="Calculating perplexity"):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length
                ).to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                
                # Accumulate loss
                loss = outputs.loss
                num_tokens = (inputs["attention_mask"] == 1).sum().item()
                
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
        
        # Calculate perplexity
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        return {
            "perplexity": perplexity,
            "avg_loss": avg_loss,
            "total_tokens": total_tokens
        }
    
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generate text from a prompt
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to use sampling
            
        Returns:
            Generated text
        """
        # Tokenize prompt
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )
        
        # Remove prompt from generated text
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
        
        return generated_text
    
    def evaluate_generation_quality(
        self,
        test_prompts: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        Evaluate generation quality on test prompts
        
        Args:
            test_prompts: List of prompts with expected topics
            
        Returns:
            List of generation results
        """
        if test_prompts is None:
            # Default Malaysian test prompts
            test_prompts = [
                {
                    "prompt": "Malaysia adalah sebuah negara yang",
                    "language": "malay",
                    "topic": "Malaysia description"
                },
                {
                    "prompt": "def calculate_fibonacci(n):",
                    "language": "code",
                    "topic": "Fibonacci function"
                },
                {
                    "prompt": "The weather in Kuala Lumpur is",
                    "language": "english",
                    "topic": "KL weather"
                },
                {
                    "prompt": "马来西亚的首都是",
                    "language": "chinese",
                    "topic": "Malaysia capital"
                },
                {
                    "prompt": "கோலாலம்பூர் என்பது",
                    "language": "tamil",
                    "topic": "About KL"
                }
            ]
        
        results = []
        
        for prompt_data in test_prompts:
            prompt = prompt_data["prompt"]
            
            logger.info(f"Generating for: {prompt[:50]}...")
            
            generated = self.generate_text(
                prompt,
                max_new_tokens=100
            )
            
            results.append({
                "prompt": prompt,
                "generated": generated,
                "language": prompt_data.get("language", "unknown"),
                "topic": prompt_data.get("topic", "unknown")
            })
        
        return results
    
    def run_malaymmlu_evaluation(
        self,
        num_shots: int = 0,
        batch_size: int = 4
    ) -> Dict[str, any]:
        """
        Run MalayMMLU benchmark evaluation
        
        Args:
            num_shots: Number of few-shot examples (0 for zero-shot)
            batch_size: Batch size for evaluation
            
        Returns:
            Evaluation results
        """
        logger.info("Running MalayMMLU evaluation")
        
        # Initialize MalayMMLU evaluator
        mmlu_evaluator = MalayMMLUEvaluator(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device
        )
        
        # Run evaluation
        results = mmlu_evaluator.evaluate(
            num_shots=num_shots,
            batch_size=batch_size
        )
        
        return results
    
    def save_results(self, results: Dict[str, any], suffix: str = ""):
        """
        Save evaluation results
        
        Args:
            results: Results dictionary
            suffix: Suffix for filename
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"baseline_eval_{self.model_name.replace('/', '_')}"
        
        if suffix:
            filename += f"_{suffix}"
        
        filename += f"_{timestamp}.json"
        
        filepath = self.output_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {filepath}")
        
        # Also save a summary
        summary_file = self.output_dir / f"summary_{timestamp}.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Baseline Evaluation Summary\n")
            f.write(f"{'=' * 50}\n")
            f.write(f"Model: {self.model_name}\n")
            f.write(f"Tokenizer: {'MaLLaM' if self.use_mallam_tokenizer else 'Original'}\n")
            f.write(f"Timestamp: {timestamp}\n\n")
            
            if "perplexity" in results:
                f.write(f"Perplexity: {results['perplexity']['perplexity']:.2f}\n")
            
            if "malaymmlu" in results:
                f.write(f"\nMalayMMLU Results:\n")
                f.write(f"Overall Accuracy: {results['malaymmlu'].get('overall_accuracy', 0):.2%}\n")
        
        logger.info(f"Summary saved to {summary_file}")
    
    def run_full_evaluation(self):
        """Run complete evaluation pipeline"""
        logger.info("Starting full baseline evaluation")
        
        results = {
            "model": self.model_name,
            "tokenizer": "MaLLaM" if self.use_mallam_tokenizer else "Original",
            "timestamp": datetime.now().isoformat()
        }
        
        # 1. Evaluate generation quality
        logger.info("Evaluating generation quality...")
        generation_results = self.evaluate_generation_quality()
        results["generation"] = generation_results
        
        # 2. Evaluate perplexity on Malaysian texts
        logger.info("Evaluating perplexity...")
        test_texts = [
            "Kuala Lumpur adalah ibu negara Malaysia.",
            "The Malaysian economy is growing steadily.",
            "Nasi lemak adalah makanan kebangsaan Malaysia.",
            "马来西亚是一个多元文化的国家。"
        ]
        perplexity_results = self.evaluate_perplexity(test_texts)
        results["perplexity"] = perplexity_results
        
        # 3. Run MalayMMLU evaluation
        try:
            logger.info("Running MalayMMLU benchmark...")
            mmlu_results = self.run_malaymmlu_evaluation(num_shots=0)
            results["malaymmlu"] = mmlu_results
        except Exception as e:
            logger.error(f"MalayMMLU evaluation failed: {e}")
            results["malaymmlu"] = {"error": str(e)}
        
        # Save results
        self.save_results(results)
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Baseline Qwen Model Evaluation")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2-0.5B",
        help="Qwen model to evaluate"
    )
    parser.add_argument(
        "--use-mallam-tokenizer",
        action="store_true",
        help="Use MaLLaM tokenizer instead of original"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results/baseline",
        help="Output directory for results"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./cache",
        help="Cache directory for models"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu)"
    )
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = BaselineQwenEvaluator(
        model_name=args.model,
        use_mallam_tokenizer=args.use_mallam_tokenizer,
        device=args.device,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir
    )
    
    # Run evaluation
    results = evaluator.run_full_evaluation()
    
    # Print summary
    print("\n" + "=" * 50)
    print("EVALUATION COMPLETE")
    print("=" * 50)
    
    if "perplexity" in results:
        print(f"Perplexity: {results['perplexity']['perplexity']:.2f}")
    
    if "malaymmlu" in results and "overall_accuracy" in results["malaymmlu"]:
        print(f"MalayMMLU Accuracy: {results['malaymmlu']['overall_accuracy']:.2%}")
    
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()