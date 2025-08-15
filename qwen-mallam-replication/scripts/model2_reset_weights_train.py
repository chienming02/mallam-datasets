"""
Model 2: Reset Weights Training Script
Train Qwen model from scratch (random initialization) with MaLLaM tokenizer
Uses DeepSpeed ZeRO-3 for memory efficiency
"""

import os
import sys
import json
import argparse
import math
from pathlib import Path
from typing import Dict, Optional, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import deepspeed
from deepspeed.ops.adam import FusedAdam
from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
    get_scheduler,
    DataCollatorForLanguageModeling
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


class ResetWeightsTrainer:
    """
    Trainer for Qwen model with reset weights (training from scratch)
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-0.5B",
        output_dir: str = "./models/reset_weights",
        cache_dir: str = "./cache",
        wandb_project: str = "qwen-mallam-reset",
        use_deepspeed: bool = True
    ):
        """
        Initialize trainer
        
        Args:
            model_name: Base Qwen model architecture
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
        self.loss_spike_count = 0
        
    def create_model_from_scratch(self, tokenizer):
        """
        Create Qwen model with random initialization
        
        Args:
            tokenizer: MaLLaM tokenizer
            
        Returns:
            Initialized model
        """
        logger.info(f"Creating {self.model_name} with random weights")
        
        # Load config
        config = AutoConfig.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True
        )
        
        # Update config for MaLLaM tokenizer
        config.vocab_size = len(tokenizer)
        config.pad_token_id = tokenizer.pad_token_id
        config.bos_token_id = tokenizer.bos_token_id
        config.eos_token_id = tokenizer.eos_token_id
        
        # Create model with config (random initialization)
        model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=True
        )
        
        # Initialize weights properly
        def init_weights(module):
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.02)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
        
        model.apply(init_weights)
        
        logger.info(f"Model created with {model.num_parameters():,} parameters")
        
        return model
    
    def create_deepspeed_config(self, train_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create DeepSpeed configuration for ZeRO-3
        
        Args:
            train_config: Training configuration
            
        Returns:
            DeepSpeed config dictionary
        """
        ds_config = {
            "train_batch_size": train_config["batch_size"] * train_config.get("gradient_accumulation_steps", 1),
            "gradient_accumulation_steps": train_config.get("gradient_accumulation_steps", 1),
            "gradient_clipping": 1.0,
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
                    "lr": train_config["learning_rate"],
                    "betas": [0.9, 0.95],
                    "eps": 1e-8,
                    "weight_decay": 0.1
                }
            },
            "scheduler": {
                "type": "WarmupDecayLR",
                "params": {
                    "warmup_min_lr": 1e-6,
                    "warmup_max_lr": train_config["learning_rate"],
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
    
    def detect_loss_spike(self, current_loss: float, window_size: int = 100) -> bool:
        """
        Detect loss spikes (following MaLLaM approach)
        
        Args:
            current_loss: Current training loss
            window_size: Window for moving average
            
        Returns:
            Whether a spike was detected
        """
        if not hasattr(self, 'loss_history'):
            self.loss_history = []
        
        self.loss_history.append(current_loss)
        
        if len(self.loss_history) > window_size:
            self.loss_history.pop(0)
        
        if len(self.loss_history) >= 20:
            recent_avg = np.mean(self.loss_history[-20:])
            overall_avg = np.mean(self.loss_history)
            
            # Spike if recent loss is 2x the overall average
            if recent_avg > 2 * overall_avg:
                self.loss_spike_count += 1
                logger.warning(f"Loss spike detected! Count: {self.loss_spike_count}")
                return True
        
        return False
    
    def train(
        self,
        train_config: Dict[str, Any],
        data_config: DataConfig,
        resume_from_checkpoint: Optional[str] = None
    ):
        """
        Main training loop
        
        Args:
            train_config: Training configuration
            data_config: Data configuration
            resume_from_checkpoint: Path to checkpoint to resume from
        """
        # Initialize WandB
        if train_config.get("use_wandb", True):
            wandb.init(
                project=self.wandb_project,
                name=f"reset_weights_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={**train_config, **data_config.__dict__}
            )
        
        # Initialize tokenizer
        logger.info("Loading MaLLaM tokenizer")
        mallam = MaLLaMTokenizer(cache_dir=self.cache_dir)
        tokenizer = mallam.tokenizer
        
        # Create model from scratch
        model = self.create_model_from_scratch(tokenizer)
        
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
            
            # Create optimizer
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=train_config["learning_rate"],
                weight_decay=0.1
            )
            
            # Create scheduler
            scheduler = get_scheduler(
                "linear",
                optimizer=optimizer,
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
        logger.info("Starting training")
        model_engine.train()
        
        progress_bar = tqdm(
            initial=start_step,
            total=train_config["total_steps"],
            desc="Training"
        )
        
        accumulated_loss = 0
        step_count = 0
        
        for step, batch in enumerate(train_dataloader, start=start_step):
            if step >= train_config["total_steps"]:
                break
            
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
                
                if (step + 1) % train_config.get("gradient_accumulation_steps", 1) == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
            
            # Update metrics
            accumulated_loss += loss.item()
            step_count += 1
            
            # Logging
            if step % train_config.get("logging_steps", 10) == 0:
                avg_loss = accumulated_loss / step_count
                
                # Check for loss spike
                if self.detect_loss_spike(avg_loss):
                    logger.warning(f"Loss spike at step {step}: {avg_loss:.4f}")
                    
                    # Optional: reload from last checkpoint if too many spikes
                    if self.loss_spike_count > 3:
                        logger.error("Too many loss spikes, consider adjusting learning rate")
                
                metrics = {
                    "loss": avg_loss,
                    "learning_rate": scheduler.get_last_lr()[0] if not self.use_deepspeed else model_engine.get_lr()[0],
                    "step": step
                }
                
                if train_config.get("use_wandb", True):
                    wandb.log(metrics)
                
                logger.info(f"Step {step}: Loss = {avg_loss:.4f}")
                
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
        
        logger.info("Training complete!")
    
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
            streaming=False  # Use smaller subset for validation
        )
        
        eval_dataloader = create_dataloader(
            tokenizer=tokenizer,
            config=eval_config,
            dataset_type="instruction"  # Use instruction data for validation
        )
        
        model.eval()
        total_loss = 0
        total_steps = 0
        max_eval_steps = 100  # Limit evaluation steps
        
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
                "loss_spike_count": self.loss_spike_count
            }, f)


def main():
    parser = argparse.ArgumentParser(description="Reset Weights Training for Qwen Model")
    
    # Model arguments
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-0.5B", help="Base Qwen model")
    parser.add_argument("--output-dir", type=str, default="./models/reset_weights", help="Output directory")
    parser.add_argument("--cache-dir", type=str, default="./cache", help="Cache directory")
    
    # Training arguments
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Warmup steps")
    parser.add_argument("--total-steps", type=int, default=100000, help="Total training steps")
    parser.add_argument("--logging-steps", type=int, default=10, help="Logging interval")
    parser.add_argument("--save-steps", type=int, default=1000, help="Save interval")
    parser.add_argument("--eval-steps", type=int, default=5000, help="Evaluation interval")
    
    # Data arguments
    parser.add_argument("--max-seq-length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data workers")
    parser.add_argument("--local-dataset-path", type=str, default=None, help="Local MDS dataset path")
    
    # Other arguments
    parser.add_argument("--use-deepspeed", action="store_true", help="Use DeepSpeed")
    parser.add_argument("--use-wandb", action="store_true", help="Use WandB logging")
    parser.add_argument("--wandb-project", type=str, default="qwen-mallam-reset", help="WandB project")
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
    trainer = ResetWeightsTrainer(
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