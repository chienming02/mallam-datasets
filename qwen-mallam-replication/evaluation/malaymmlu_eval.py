"""
MalayMMLU Evaluation System for Qwen-MaLLaM models
Comprehensive evaluation on Malaysian language understanding tasks
"""

import os
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import numpy as np
from dataclasses import dataclass
from collections import defaultdict
import pandas as pd
from datetime import datetime

from transformers import PreTrainedModel, PreTrainedTokenizer
from datasets import load_dataset
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class MMLUTask:
    """MalayMMLU task configuration"""
    name: str
    subject: str
    language: str
    num_choices: int = 4
    metric: str = "accuracy"


class MalayMMLUDataset(Dataset):
    """
    Dataset for MalayMMLU evaluation
    """
    
    # MalayMMLU task categories
    TASK_CATEGORIES = {
        "STEM": [
            "mathematics", "physics", "chemistry", "biology",
            "computer_science", "engineering", "statistics"
        ],
        "Humanities": [
            "history", "geography", "philosophy", "literature",
            "malay_culture", "islamic_studies"
        ],
        "Social_Sciences": [
            "economics", "politics", "sociology", "psychology",
            "malaysian_studies", "asean_studies"
        ],
        "Language": [
            "malay_language", "english_language", "mandarin_language",
            "tamil_language", "arabic_language", "jawi"
        ],
        "Professional": [
            "law", "medicine", "business", "accounting",
            "education", "public_administration"
        ]
    }
    
    def __init__(
        self,
        task_name: Optional[str] = None,
        split: str = "test",
        num_shots: int = 0,
        cache_dir: str = "./cache",
        seed: int = 42
    ):
        """
        Initialize MalayMMLU dataset
        
        Args:
            task_name: Specific task or None for all tasks
            split: Dataset split (test/validation)
            num_shots: Number of few-shot examples
            cache_dir: Cache directory
            seed: Random seed for few-shot sampling
        """
        self.task_name = task_name
        self.split = split
        self.num_shots = num_shots
        self.cache_dir = cache_dir
        self.seed = seed
        
        # Set random seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Load dataset
        self.data = self._load_malaymmlu_data()
        self.few_shot_examples = self._prepare_few_shot_examples() if num_shots > 0 else None
    
    def _load_malaymmlu_data(self) -> List[Dict]:
        """
        Load MalayMMLU data
        
        Returns:
            List of examples
        """
        try:
            # Try to load from HuggingFace
            dataset = load_dataset(
                "mesolitica/malaysian-mmlu",  # or appropriate dataset name
                cache_dir=self.cache_dir,
                split=self.split
            )
            
            data = []
            for item in dataset:
                data.append({
                    "question": item.get("question", item.get("soalan", "")),
                    "choices": item.get("choices", item.get("pilihan", [])),
                    "answer": item.get("answer", item.get("jawapan", 0)),
                    "subject": item.get("subject", item.get("subjek", "general")),
                    "language": item.get("language", item.get("bahasa", "malay"))
                })
            
            return data
            
        except Exception as e:
            logger.warning(f"Could not load MalayMMLU from HuggingFace: {e}")
            
            # Generate synthetic MalayMMLU-style data for testing
            return self._generate_synthetic_malaymmlu()
    
    def _generate_synthetic_malaymmlu(self) -> List[Dict]:
        """
        Generate synthetic MalayMMLU data for testing
        
        Returns:
            List of synthetic examples
        """
        synthetic_data = []
        
        # Malay examples
        malay_questions = [
            {
                "question": "Apakah ibu negara Malaysia?",
                "choices": ["Kuala Lumpur", "Putrajaya", "Johor Bahru", "Penang"],
                "answer": 0,
                "subject": "geography",
                "language": "malay"
            },
            {
                "question": "Siapakah Perdana Menteri Malaysia yang pertama?",
                "choices": ["Tun Dr. Mahathir", "Tunku Abdul Rahman", "Tun Hussein Onn", "Tun Abdul Razak"],
                "answer": 1,
                "subject": "history",
                "language": "malay"
            },
            {
                "question": "Berapakah bilangan negeri di Malaysia?",
                "choices": ["11", "12", "13", "14"],
                "answer": 2,
                "subject": "malaysian_studies",
                "language": "malay"
            }
        ]
        
        # English examples
        english_questions = [
            {
                "question": "What is the national flower of Malaysia?",
                "choices": ["Hibiscus", "Rafflesia", "Orchid", "Jasmine"],
                "answer": 0,
                "subject": "malaysian_studies",
                "language": "english"
            },
            {
                "question": "Which year did Malaysia gain independence?",
                "choices": ["1955", "1957", "1963", "1965"],
                "answer": 1,
                "subject": "history",
                "language": "english"
            }
        ]
        
        # Math/Science examples
        stem_questions = [
            {
                "question": "Jika x + 5 = 12, berapakah nilai x?",
                "choices": ["5", "6", "7", "8"],
                "answer": 2,
                "subject": "mathematics",
                "language": "malay"
            },
            {
                "question": "What is the chemical formula for water?",
                "choices": ["H2O", "CO2", "O2", "H2O2"],
                "answer": 0,
                "subject": "chemistry",
                "language": "english"
            }
        ]
        
        synthetic_data.extend(malay_questions)
        synthetic_data.extend(english_questions)
        synthetic_data.extend(stem_questions)
        
        # Duplicate to create larger dataset
        synthetic_data = synthetic_data * 10
        
        return synthetic_data
    
    def _prepare_few_shot_examples(self) -> Dict[str, List[Dict]]:
        """
        Prepare few-shot examples for each subject
        
        Returns:
            Dictionary of few-shot examples by subject
        """
        few_shot_examples = defaultdict(list)
        
        # Group data by subject
        subject_data = defaultdict(list)
        for item in self.data:
            subject_data[item["subject"]].append(item)
        
        # Sample few-shot examples for each subject
        for subject, items in subject_data.items():
            if len(items) > self.num_shots:
                indices = np.random.choice(len(items), self.num_shots, replace=False)
                few_shot_examples[subject] = [items[i] for i in indices]
            else:
                few_shot_examples[subject] = items[:self.num_shots]
        
        return few_shot_examples
    
    def format_prompt(self, item: Dict, include_few_shot: bool = True) -> str:
        """
        Format prompt for model input
        
        Args:
            item: Question item
            include_few_shot: Whether to include few-shot examples
            
        Returns:
            Formatted prompt
        """
        prompt = ""
        
        # Add few-shot examples if available
        if include_few_shot and self.few_shot_examples:
            subject = item.get("subject", "general")
            if subject in self.few_shot_examples:
                for example in self.few_shot_examples[subject]:
                    prompt += self._format_single_example(example, include_answer=True)
                    prompt += "\n\n"
        
        # Add current question
        prompt += self._format_single_example(item, include_answer=False)
        
        return prompt
    
    def _format_single_example(self, item: Dict, include_answer: bool = False) -> str:
        """
        Format a single example
        
        Args:
            item: Question item
            include_answer: Whether to include answer
            
        Returns:
            Formatted example
        """
        question = item["question"]
        choices = item["choices"]
        
        # Format choices
        choice_text = ""
        for i, choice in enumerate(choices):
            choice_text += f"{chr(65 + i)}. {choice}\n"
        
        prompt = f"Soalan/Question: {question}\n\n{choice_text}"
        
        if include_answer:
            answer_idx = item["answer"]
            answer_letter = chr(65 + answer_idx)
            prompt += f"\nJawapan/Answer: {answer_letter}"
        else:
            prompt += "\nJawapan/Answer:"
        
        return prompt
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        prompt = self.format_prompt(item)
        
        return {
            "prompt": prompt,
            "question": item["question"],
            "choices": item["choices"],
            "answer": item["answer"],
            "subject": item["subject"],
            "language": item["language"]
        }


class MalayMMLUEvaluator:
    """
    Evaluator for MalayMMLU benchmark
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[torch.device] = None
    ):
        """
        Initialize evaluator
        
        Args:
            model: Model to evaluate
            tokenizer: Tokenizer
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Ensure model is on device and in eval mode
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def evaluate_multiple_choice(
        self,
        prompt: str,
        choices: List[str],
        max_length: int = 2048
    ) -> Tuple[int, List[float]]:
        """
        Evaluate multiple choice question
        
        Args:
            prompt: Question prompt
            choices: List of choices
            max_length: Maximum sequence length
            
        Returns:
            Predicted answer index and probabilities
        """
        # Prepare prompts with each choice
        choice_prompts = []
        for i, choice in enumerate(choices):
            choice_letter = chr(65 + i)
            full_prompt = f"{prompt} {choice_letter}"
            choice_prompts.append(full_prompt)
        
        # Tokenize all prompts
        inputs = self.tokenizer(
            choice_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(self.device)
        
        # Get model outputs
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
        
        # Calculate probabilities for each choice
        # We look at the probability of generating the choice letter
        choice_probs = []
        
        for i, choice in enumerate(choices):
            choice_letter = chr(65 + i)
            choice_token_id = self.tokenizer.encode(choice_letter, add_special_tokens=False)[0]
            
            # Get logit for this choice token at the last position
            choice_logit = logits[i, -1, choice_token_id]
            choice_probs.append(choice_logit.item())
        
        # Convert to probabilities
        choice_probs = torch.tensor(choice_probs)
        choice_probs = F.softmax(choice_probs, dim=0).tolist()
        
        # Get prediction
        predicted_idx = np.argmax(choice_probs)
        
        return predicted_idx, choice_probs
    
    def evaluate(
        self,
        task_name: Optional[str] = None,
        num_shots: int = 0,
        batch_size: int = 4,
        max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Run MalayMMLU evaluation
        
        Args:
            task_name: Specific task or None for all
            num_shots: Number of few-shot examples
            batch_size: Batch size for evaluation
            max_samples: Maximum samples to evaluate (for testing)
            
        Returns:
            Evaluation results
        """
        logger.info(f"Starting MalayMMLU evaluation (shots={num_shots})")
        
        # Create dataset
        dataset = MalayMMLUDataset(
            task_name=task_name,
            num_shots=num_shots
        )
        
        # Limit samples if specified
        if max_samples:
            dataset.data = dataset.data[:max_samples]
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=1,  # Process one at a time for multiple choice
            shuffle=False
        )
        
        # Evaluation metrics
        results_by_subject = defaultdict(lambda: {"correct": 0, "total": 0})
        results_by_language = defaultdict(lambda: {"correct": 0, "total": 0})
        all_predictions = []
        
        # Evaluate
        for batch in tqdm(dataloader, desc="Evaluating"):
            prompt = batch["prompt"][0]
            choices = batch["choices"][0]
            answer = batch["answer"][0].item()
            subject = batch["subject"][0]
            language = batch["language"][0]
            
            # Get prediction
            predicted_idx, probs = self.evaluate_multiple_choice(prompt, choices)
            
            # Check if correct
            is_correct = predicted_idx == answer
            
            # Update metrics
            results_by_subject[subject]["total"] += 1
            results_by_subject[subject]["correct"] += int(is_correct)
            
            results_by_language[language]["total"] += 1
            results_by_language[language]["correct"] += int(is_correct)
            
            # Store prediction
            all_predictions.append({
                "question": batch["question"][0],
                "predicted": predicted_idx,
                "actual": answer,
                "correct": is_correct,
                "probabilities": probs,
                "subject": subject,
                "language": language
            })
        
        # Calculate accuracies
        subject_accuracies = {}
        for subject, metrics in results_by_subject.items():
            if metrics["total"] > 0:
                accuracy = metrics["correct"] / metrics["total"]
                subject_accuracies[subject] = {
                    "accuracy": accuracy,
                    "correct": metrics["correct"],
                    "total": metrics["total"]
                }
        
        language_accuracies = {}
        for language, metrics in results_by_language.items():
            if metrics["total"] > 0:
                accuracy = metrics["correct"] / metrics["total"]
                language_accuracies[language] = {
                    "accuracy": accuracy,
                    "correct": metrics["correct"],
                    "total": metrics["total"]
                }
        
        # Calculate overall accuracy
        total_correct = sum(m["correct"] for m in results_by_subject.values())
        total_questions = sum(m["total"] for m in results_by_subject.values())
        overall_accuracy = total_correct / total_questions if total_questions > 0 else 0
        
        # Calculate category accuracies
        category_accuracies = {}
        for category, subjects in MalayMMLUDataset.TASK_CATEGORIES.items():
            category_correct = 0
            category_total = 0
            
            for subject in subjects:
                if subject in results_by_subject:
                    category_correct += results_by_subject[subject]["correct"]
                    category_total += results_by_subject[subject]["total"]
            
            if category_total > 0:
                category_accuracies[category] = {
                    "accuracy": category_correct / category_total,
                    "correct": category_correct,
                    "total": category_total
                }
        
        # Compile results
        results = {
            "overall_accuracy": overall_accuracy,
            "total_correct": total_correct,
            "total_questions": total_questions,
            "subject_accuracies": subject_accuracies,
            "language_accuracies": language_accuracies,
            "category_accuracies": category_accuracies,
            "num_shots": num_shots,
            "predictions": all_predictions[:10]  # Sample of predictions
        }
        
        return results
    
    def print_results(self, results: Dict[str, Any]):
        """
        Print evaluation results
        
        Args:
            results: Evaluation results
        """
        print("\n" + "=" * 60)
        print("MalayMMLU Evaluation Results")
        print("=" * 60)
        
        print(f"\nOverall Accuracy: {results['overall_accuracy']:.2%}")
        print(f"Correct: {results['total_correct']}/{results['total_questions']}")
        
        # Category results
        if results.get("category_accuracies"):
            print("\nAccuracy by Category:")
            for category, metrics in results["category_accuracies"].items():
                print(f"  {category}: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
        
        # Language results
        if results.get("language_accuracies"):
            print("\nAccuracy by Language:")
            for language, metrics in results["language_accuracies"].items():
                print(f"  {language}: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
        
        # Subject results (top 5)
        if results.get("subject_accuracies"):
            print("\nTop 5 Subjects:")
            sorted_subjects = sorted(
                results["subject_accuracies"].items(),
                key=lambda x: x[1]["accuracy"],
                reverse=True
            )[:5]
            
            for subject, metrics in sorted_subjects:
                print(f"  {subject}: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        """
        Save evaluation results
        
        Args:
            results: Evaluation results
            output_path: Path to save results
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add metadata
        results["timestamp"] = datetime.now().isoformat()
        results["model"] = self.model.config.name_or_path if hasattr(self.model.config, "name_or_path") else "unknown"
        
        # Save JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_path}")
        
        # Save summary CSV
        csv_path = output_path.with_suffix('.csv')
        summary_data = []
        
        for subject, metrics in results.get("subject_accuracies", {}).items():
            summary_data.append({
                "subject": subject,
                "accuracy": metrics["accuracy"],
                "correct": metrics["correct"],
                "total": metrics["total"]
            })
        
        if summary_data:
            df = pd.DataFrame(summary_data)
            df.to_csv(csv_path, index=False)
            logger.info(f"Summary CSV saved to {csv_path}")


def compare_models(results_paths: List[str], output_path: str):
    """
    Compare results from multiple models
    
    Args:
        results_paths: Paths to result JSON files
        output_path: Path to save comparison
    """
    comparison = {}
    
    for path in results_paths:
        with open(path, 'r') as f:
            results = json.load(f)
            
        model_name = Path(path).stem
        comparison[model_name] = {
            "overall_accuracy": results["overall_accuracy"],
            "category_accuracies": results.get("category_accuracies", {}),
            "language_accuracies": results.get("language_accuracies", {})
        }
    
    # Create comparison DataFrame
    comparison_data = []
    for model, metrics in comparison.items():
        row = {"model": model, "overall": metrics["overall_accuracy"]}
        
        # Add category accuracies
        for category, cat_metrics in metrics["category_accuracies"].items():
            row[f"cat_{category}"] = cat_metrics["accuracy"]
        
        # Add language accuracies
        for language, lang_metrics in metrics["language_accuracies"].items():
            row[f"lang_{language}"] = lang_metrics["accuracy"]
        
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values("overall", ascending=False)
    
    # Save comparison
    df.to_csv(output_path, index=False)
    print(f"\nModel Comparison saved to {output_path}")
    print("\n" + df.to_string(index=False))
    
    return df


if __name__ == "__main__":
    # Test evaluation system
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Testing MalayMMLU Evaluation System")
    
    # Load a small model for testing
    model_name = "gpt2"  # Use small model for testing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Initialize evaluator
    evaluator = MalayMMLUEvaluator(model, tokenizer)
    
    # Run evaluation
    results = evaluator.evaluate(
        num_shots=0,
        max_samples=10  # Limit for testing
    )
    
    # Print results
    evaluator.print_results(results)
    
    # Save results
    evaluator.save_results(results, "./test_malaymmlu_results.json")