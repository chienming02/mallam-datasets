"""
Model 3: Continued Training Script
Continue training from Qwen pretrained weights with MaLLaM tokenizer
Uses careful learning rate scheduling for stability
"""

import os
import sys
import json
import argparse
import math
from pathlib import Path
from typing import Dict, Optional, Any, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import deepspeed
from transformers import (
    AutoModelForCausalLM,
    get_scheduler,
    get_cosine_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np
from datetime import datetime
import wandb

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.tokenizer_utils import MaLLaMTokenizer
from data.data_loader import MaLLaMDataset, DataConfig, create_dataloader

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ContinuedTrainer:
    """
    Trainer for continued training from Qwen pretrained weights
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-0.5B",
        output_dir: str = "./models/continued_training",
        cache_dir: str = "./cache",
        wandb_project: str = "qwen-mallam-continued",
        use_deepspeed: bool = True
    ):
        """
        Initialize trainer
        
        Args:
            model_name: Pretrained Qwen model to start from
            output_dir: Directory for checkpoints
            cache_dir: Cache directory
            wandb_project: WandB project name
            use_deepspeed: Whether to use DeepSpeed
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = cache_dir
        self.wandb_project = wandb_project
        self.use_deepspeed = use_deepspeed
        
        # Training state
        self.global_step = 0
        self.best_loss = float('inf')
        self.learning_rate_history = []
        
    def load_pretrained_model(self, tokenizer):
        """
        Load pretrained Qwen model and adapt for MaLLaM tokenizer
        
        Args:
            tokenizer: MaLLaM tokenizer
            
        Returns:
            Adapted model
        """
        logger.info(f"Loading pretrained {self.model_name}")
        
        # Load pretrained model
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        
        # Resize embeddings for MaLLaM tokenizer
        original_vocab_size = model.config.vocab_size
        new_vocab_size = len(tokenizer)
        
        if original_vocab_size != new_vocab_size:
            logger.info(f"Resizing embeddings: {original_vocab_size} -> {new_vocab_size}")
            model.resize_token_embeddings(new_vocab_size)
            
            # Initialize new embeddings with small random values
            with torch.no_grad():
                if new_vocab_size > original_vocab_size:
                    # Initialize new tokens
                    model.get_input_embeddings().weight[original_vocab_size:].normal_(0, 0.02)
                    model.get_output_embeddings().weight[original_vocab_size:].normal_(0, 0.02)
        
        # Update config
        model.config.vocab_size = new_vocab_size
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.bos_token_id = tokenizer.bos_token_id
        model.config.eos_token_id = tokenizer.eos_token_id
        
        logger.info(f"Model loaded with {model.num_parameters():,} parameters")
        
        return model
    
    def create_adaptive_scheduler(
        self,
        optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        min_lr_ratio: float = 0.1
    ):
        """
        Create adaptive learning rate scheduler for continued training
        
        Args:
            optimizer: Optimizer
            num_warmup_steps: Warmup steps
            num_training_steps: Total training steps
            min_lr_ratio: Minimum LR as ratio of initial LR
            
        Returns:
            Scheduler
        """
        def lr_lambda(current_step: int):
            # Warmup phase
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            
            # Cosine decay with minimum
            progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            decayed = (1 - min_lr_ratio) * cosine_decay + min_lr_ratio
            
            return decayed
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return scheduler
    
    def create_deepspeed_config(self, train_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create DeepSpeed configuration optimized for continued training
        
        Args:
            train_config: Training configuration
            
        Returns:
            DeepSpeed config dictionary
        """
        # Lower learning rate for continued training stability
        adjusted_lr = train_config["learning_rate"] * 0.5
        
        ds_config = {
            "train_batch_size": train_config["batch_size"] * train_config.get("gradient_accumulation_steps", 1),
            "gradient_accumulation_steps": train_config.get("gradient_accumulation_steps", 1),
            "gradient_clipping": 0.5,  # More aggressive clipping for stability
            "steps_per_print": 10,
            "zero_optimization": {
                "stage": 3,
                "offload_optimizer": {
                    "device": "cpu",
                    "pin_memory": True
                },
                "offload_param": {
                    "device": "cpu",
                    "pin_memory": True
                },
                "overlap_comm": True,
                "contiguous_gradients": True,
                "sub_group_size": 1e9,
                "reduce_bucket_size": 1e9,
                "stage3_prefetch_bucket_size": 0.94e9,
                "stage3_param_persistence_threshold": 1e5,
                "stage3_max_live_parameters": 1e9,
                "stage3_max_reuse_distance": 1e9,
                "stage3_gather_16bit_weights_on_model_save": True
            },
            "bf16": {
                "enabled": True
            },
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": adjusted_lr,
                    "betas": [0.9, 0.999],  # More conservative betas
                    "eps": 1e-8,
                    "weight_decay": 0.01  # Lower weight decay
                }
            },
            "scheduler": {
                "type": "WarmupDecayLR",
                "params": {
                    "warmup_min_lr": 1e-7,
                    "warmup_max_lr": adjusted_lr,
                    "warmup_num_steps": train_config["warmup_steps"],
                    "total_num_steps": train_config["total_steps"]
                }
            },
            "activation_checkpointing": {
                "partition_activations": True,
                "cpu_checkpointing": True,
                "contiguous_memory_optimization": False,
                "number_checkpoints": None,
                "synchronize_checkpoint_boundary": False,
                "profile": False
            },
            "wall_clock_breakdown": False
        }
        
        return ds_config
    
    def compute_layer_wise_learning_rates(
        self,
        model: nn.Module,
        base_lr: float,
        layer_decay: float = 0.95
    ) -> List[Dict[str, Any]]:
        """
        Compute layer-wise learning rates for better stability
        
        Args:
            model: Model
            base_lr: Base learning rate
            layer_decay: Decay factor per layer
            
        Returns:
            Parameter groups with different learning rates
        """
        parameter_groups = []
        
        # Get total number of layers
        num_layers = model.config.num_hidden_layers
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            
            # Determine layer index
            layer_id = None
            if "layers." in name:
                layer_id = int(name.split("layers.")[1].split(".")[0])
            
            # Calculate learning rate
            if layer_id is not None:
                # Layer-specific learning rate
                lr_scale = layer_decay ** (num_layers - layer_id - 1)
                lr = base_lr * lr_scale
            elif "embed" in name:
                # Embedding layers - lower learning rate
                lr = base_lr * 0.5
            elif "lm_head" in name or "output" in name:
                # Output layers - full learning rate
                lr = base_lr
            else:
                # Default
                lr = base_lr * 0.75
            
            parameter_groups.append({
                "params": [param],
                "lr": lr,
                "name": name
            })
        
        return parameter_groups
    
    def train(
        self,
        train_config: Dict[str, Any],
        data_config: DataConfig,
        resume_from_checkpoint: Optional[str] = None
    ):
        """
        Main training loop with careful optimization for continued training
        
        Args:
            train_config: Training configuration
            data_config: Data configuration
            resume_from_checkpoint: Path to checkpoint to resume from
        """
        # Initialize WandB
        if train_config.get("use_wandb", True):
            wandb.init(
                project=self.wandb_project,
                name=f"continued_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={**train_config, **data_config.__dict__}
            )
        
        # Initialize tokenizer
        logger.info("Loading MaLLaM tokenizer")
        mallam = MaLLaMTokenizer(cache_dir=self.cache_dir)
        tokenizer = mallam.tokenizer
        
        # Load pretrained model
        model = self.load_pretrained_model(tokenizer)
        
        # Freeze early layers initially (optional for stability)
        if train_config.get("freeze_early_layers", False):
            layers_to_freeze = train_config.get("num_layers_to_freeze", 4)
            for i in range(layers_to_freeze):
                for param in model.model.layers[i].parameters():
                    param.requires_grad = False
            logger.info(f"Froze first {layers_to_freeze} layers")
        
        # Create dataloader
        logger.info("Creating dataloader")
        train_dataloader = create_dataloader(
            tokenizer=tokenizer,
            config=data_config,
            dataset_type="pretrain",
            local_dataset_path=train_config.get("local_dataset_path")
        )
        
        if self.use_deepspeed:
            # Initialize DeepSpeed
            logger.info("Initializing DeepSpeed")
            
            ds_config = self.create_deepspeed_config(train_config)
            
            model_engine, optimizer, _, scheduler = deepspeed.initialize(
                model=model,
                config=ds_config,
                model_parameters=model.parameters()
            )
            
            device = model_engine.local_rank
        else:
            # Standard PyTorch training
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            
            # Create optimizer with layer-wise learning rates
            if train_config.get("use_layer_wise_lr", True):
                parameter_groups = self.compute_layer_wise_learning_rates(
                    model,
                    train_config["learning_rate"]
                )
                optimizer = torch.optim.AdamW(
                    parameter_groups,
                    weight_decay=0.01
                )
            else:
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=train_config["learning_rate"],
                    weight_decay=0.01
                )
            
            # Create adaptive scheduler
            scheduler = self.create_adaptive_scheduler(
                optimizer,
                num_warmup_steps=train_config["warmup_steps"],
                num_training_steps=train_config["total_steps"]
            )
            
            model_engine = model
        
        # Resume from checkpoint if specified
        start_step = 0
        if resume_from_checkpoint:
            logger.info(f"Resuming from checkpoint: {resume_from_checkpoint}")
            if self.use_deepspeed:
                _, client_state = model_engine.load_checkpoint(
                    resume_from_checkpoint,
                    load_optimizer_states=True,
                    load_lr_scheduler_states=True
                )
                start_step = client_state.get("step", 0)
            else:
                checkpoint = torch.load(resume_from_checkpoint)
                model.load_state_dict(checkpoint["model_state_dict"])
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                start_step = checkpoint.get("step", 0)
        
        # Training loop
        logger.info("Starting continued training")
        model_engine.train()
        
        progress_bar = tqdm(
            initial=start_step,
            total=train_config["total_steps"],
            desc="Training"
        )
        
        accumulated_loss = 0
        step_count = 0
        gradient_norms = []
        
        for step, batch in enumerate(train_dataloader, start=start_step):
            if step >= train_config["total_steps"]:
                break
            
            # Unfreeze layers gradually
            if train_config.get("freeze_early_layers", False):
                unfreeze_step = train_config.get("unfreeze_step", 5000)
                if step == unfreeze_step:
                    for param in model.parameters():
                        param.requires_grad = True
                    logger.info("Unfroze all layers")
            
            # Move batch to device
            if not self.use_deepspeed:
                batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model_engine(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                labels=batch["labels"]
            )
            
            loss = outputs.loss
            
            # Backward pass
            if self.use_deepspeed:
                model_engine.backward(loss)
                model_engine.step()
            else:
                loss.backward()
                
                # Calculate gradient norm for monitoring
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                gradient_norms.append(total_norm)
                
                if (step + 1) % train_config.get("gradient_accumulation_steps", 1) == 0:
                    # Adaptive gradient clipping
                    if len(gradient_norms) > 100:
                        clip_value = np.percentile(gradient_norms[-100:], 95)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            
            # Update metrics
            accumulated_loss += loss.item()
            step_count += 1
            
            # Record learning rate
            current_lr = scheduler.get_last_lr()[0] if not self.use_deepspeed else model_engine.get_lr()[0]
            self.learning_rate_history.append(current_lr)
            
            # Logging
            if step % train_config.get("logging_steps", 10) == 0:
                avg_loss = accumulated_loss / step_count
                
                metrics = {
                    "loss": avg_loss,
                    "learning_rate": current_lr,
                    "step": step
                }
                
                if gradient_norms:
                    metrics["gradient_norm"] = np.mean(gradient_norms[-10:])
                
                if train_config.get("use_wandb", True):
                    wandb.log(metrics)
                
                logger.info(f"Step {step}: Loss = {avg_loss:.4f}, LR = {current_lr:.2e}")
                
                accumulated_loss = 0
                step_count = 0
            
            # Save checkpoint
            if step % train_config.get("save_steps", 1000) == 0:
                self.save_checkpoint(
                    model_engine,
                    optimizer,
                    scheduler,
                    step,
                    tokenizer
                )
            
            # Evaluation
            if step % train_config.get("eval_steps", 5000) == 0:
                eval_loss = self.evaluate(
                    model_engine,
                    tokenizer,
                    data_config,
                    device if not self.use_deepspeed else None
                )
                
                if eval_loss < self.best_loss:
                    self.best_loss = eval_loss
                    self.save_checkpoint(
                        model_engine,
                        optimizer,
                        scheduler,
                        step,
                        tokenizer,
                        is_best=True
                    )
                
                model_engine.train()
            
            progress_bar.update(1)
        
        progress_bar.close()
        
        # Save final model
        self.save_checkpoint(
            model_engine,
            optimizer,
            scheduler,
            train_config["total_steps"],
            tokenizer,
            is_final=True
        )
        
        if train_config.get("use_wandb", True):
            wandb.finish()
        
        logger.info("Continued training complete!")
    
    def evaluate(
        self,
        model,
        tokenizer,
        data_config: DataConfig,
        device: Optional[torch.device] = None
    ) -> float:
        """
        Evaluate model on validation set
        
        Args:
            model: Model to evaluate
            tokenizer: Tokenizer
            data_config: Data configuration
            device: Device to use
            
        Returns:
            Average validation loss
        """
        logger.info("Running evaluation")
        
        # Create validation dataloader
        eval_config = DataConfig(
            max_seq_length=data_config.max_seq_length,
            batch_size=data_config.batch_size,
            num_workers=data_config.num_workers,
            shuffle=False,
            streaming=False
        )
        
        eval_dataloader = create_dataloader(
            tokenizer=tokenizer,
            config=eval_config,
            dataset_type="instruction"
        )
        
        model.eval()
        total_loss = 0
        total_steps = 0
        max_eval_steps = 100
        
        with torch.no_grad():
            for step, batch in enumerate(eval_dataloader):
                if step >= max_eval_steps:
                    break
                
                if device and not self.use_deepspeed:
                    batch = {k: v.to(device) for k, v in batch.items()}
                
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask"),
                    labels=batch["labels"]
                )
                
                total_loss += outputs.loss.item()
                total_steps += 1
        
        avg_loss = total_loss / max(total_steps, 1)
        logger.info(f"Evaluation loss: {avg_loss:.4f}")
        
        return avg_loss
    
    def save_checkpoint(
        self,
        model,
        optimizer,
        scheduler,
        step: int,
        tokenizer,
        is_best: bool = False,
        is_final: bool = False
    ):
        """
        Save training checkpoint
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            scheduler: Scheduler state
            step: Current training step
            tokenizer: Tokenizer to save
            is_best: Whether this is the best checkpoint
            is_final: Whether this is the final checkpoint
        """
        if is_final:
            checkpoint_dir = self.output_dir / "final"
        elif is_best:
            checkpoint_dir = self.output_dir / "best"
        else:
            checkpoint_dir = self.output_dir / f"checkpoint-{step}"
        
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving checkpoint to {checkpoint_dir}")
        
        if self.use_deepspeed:
            # DeepSpeed checkpoint
            model.save_checkpoint(
                str(checkpoint_dir),
                client_state={"step": step}
            )
        else:
            # PyTorch checkpoint
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "step": step
            }, checkpoint_dir / "checkpoint.pt")
            
            # Save model
            model.save_pretrained(checkpoint_dir)
        
        # Save tokenizer
        tokenizer.save_pretrained(checkpoint_dir)
        
        # Save training state
        with open(checkpoint_dir / "training_state.json", "w") as f:
            json.dump({
                "step": step,
                "best_loss": self.best_loss,
                "learning_rate_history": self.learning_rate_history[-1000:]  # Save last 1000 LRs
            }, f)


def main():
    parser = argparse.ArgumentParser(description="Continued Training for Qwen Model")
    
    # Model arguments
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-0.5B", help="Pretrained Qwen model")
    parser.add_argument("--output-dir", type=str, default="./models/continued_training", help="Output directory")
    parser.add_argument("--cache-dir", type=str, default="./cache", help="Cache directory")
    
    # Training arguments
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate (lower for continued training)")
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Warmup steps")
    parser.add_argument("--total-steps", type=int, default=50000, help="Total training steps")
    parser.add_argument("--logging-steps", type=int, default=10, help="Logging interval")
    parser.add_argument("--save-steps", type=int, default=1000, help="Save interval")
    parser.add_argument("--eval-steps", type=int, default=5000, help="Evaluation interval")
    
    # Continued training specific
    parser.add_argument("--freeze-early-layers", action="store_true", help="Freeze early layers initially")
    parser.add_argument("--num-layers-to-freeze", type=int, default=4, help="Number of layers to freeze")
    parser.add_argument("--unfreeze-step", type=int, default=5000, help="Step to unfreeze all layers")
    parser.add_argument("--use-layer-wise-lr", action="store_true", help="Use layer-wise learning rates")
    
    # Data arguments
    parser.add_argument("--max-seq-length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data workers")
    parser.add_argument("--local-dataset-path", type=str, default=None, help="Local MDS dataset path")
    
    # Other arguments
    parser.add_argument("--use-deepspeed", action="store_true", help="Use DeepSpeed")
    parser.add_argument("--use-wandb", action="store_true", help="Use WandB logging")
    parser.add_argument("--wandb-project", type=str, default="qwen-mallam-continued", help="WandB project")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    # Create training config
    train_config = {
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "total_steps": args.total_steps,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "freeze_early_layers": args.freeze_early_layers,
        "num_layers_to_freeze": args.num_layers_to_freeze,
        "unfreeze_step": args.unfreeze_step,
        "use_layer_wise_lr": args.use_layer_wise_lr,
        "use_wandb": args.use_wandb,
        "local_dataset_path": args.local_dataset_path
    }
    
    # Create data config
    data_config = DataConfig(
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        streaming=True
    )
    
    # Initialize trainer
    trainer = ContinuedTrainer(
        model_name=args.model,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        wandb_project=args.wandb_project,
        use_deepspeed=args.use_deepspeed
    )
    
    # Start training
    trainer.train(
        train_config=train_config,
        data_config=data_config,
        resume_from_checkpoint=args.resume
    )


if __name__ == "__main__":
    main()