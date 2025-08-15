#!/usr/bin/env python3
"""
Download script for MaLLaM datasets
Handles both MosaicML streaming format and regular HuggingFace datasets
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def install_huggingface_cli():
    """Install huggingface-hub if not available"""
    try:
        import huggingface_hub
        return True
    except ImportError:
        logger.info("Installing huggingface-hub...")
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface-hub"], check=True)
        return True


def download_with_hf_cli(dataset_name: str, output_dir: str):
    """Download dataset using huggingface-cli"""
    cmd = [
        "huggingface-cli", "download",
        dataset_name,
        "--repo-type", "dataset",
        "--local-dir", output_dir,
        "--local-dir-use-symlinks", "False"
    ]
    
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        logger.info(f"Successfully downloaded to {output_dir}")
        return True
    else:
        logger.error(f"Download failed: {result.stderr}")
        return False


def download_with_git_lfs(dataset_url: str, output_dir: str):
    """Download dataset using git lfs"""
    # Check if git lfs is installed
    try:
        subprocess.run(["git", "lfs", "version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.error("git-lfs not installed. Install with: git lfs install")
        return False
    
    cmd = ["git", "clone", dataset_url, output_dir]
    logger.info(f"Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        logger.info(f"Successfully cloned to {output_dir}")
        return True
    else:
        logger.error(f"Clone failed: {result.stderr}")
        return False


def download_with_python_api(dataset_name: str, output_dir: str):
    """Download using Python API (for smaller datasets)"""
    try:
        from huggingface_hub import snapshot_download
        
        logger.info(f"Downloading {dataset_name} using Python API...")
        snapshot_download(
            repo_id=dataset_name,
            repo_type="dataset",
            local_dir=output_dir,
            local_dir_use_symlinks=False,
            resume_download=True
        )
        logger.info(f"Successfully downloaded to {output_dir}")
        return True
    except Exception as e:
        logger.error(f"Python API download failed: {e}")
        return False


def verify_mosaic_dataset(dataset_dir: str) -> bool:
    """Verify that MosaicML dataset is properly downloaded"""
    dataset_path = Path(dataset_dir)
    
    # Check for required files
    required_files = ["index.json"]
    
    for file in required_files:
        if not (dataset_path / file).exists():
            logger.warning(f"Missing required file: {file}")
            return False
    
    # Check for shard files
    shard_files = list(dataset_path.glob("*.mds"))
    if not shard_files:
        logger.warning("No .mds shard files found")
        return False
    
    logger.info(f"Dataset verified: {len(shard_files)} shard files found")
    return True


def download_dataset(
    dataset_name: str,
    output_dir: str,
    method: str = "auto"
) -> bool:
    """
    Download dataset with specified method
    
    Args:
        dataset_name: HuggingFace dataset name (e.g., malaysia-ai/mosaic-combine-all)
        output_dir: Local directory to save dataset
        method: Download method (auto, cli, git, python)
    
    Returns:
        Success status
    """
    output_path = Path(output_dir)
    
    # Check if already exists
    if output_path.exists():
        if dataset_name.endswith("mosaic-combine-all"):
            if verify_mosaic_dataset(output_dir):
                logger.info(f"Dataset already exists and verified at {output_dir}")
                return True
        else:
            logger.info(f"Dataset directory already exists at {output_dir}")
            return True
    
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Prepare dataset URL
    dataset_url = f"https://huggingface.co/datasets/{dataset_name}"
    
    success = False
    
    if method == "auto" or method == "cli":
        # Try huggingface-cli first
        if install_huggingface_cli():
            success = download_with_hf_cli(dataset_name, output_dir)
            if success:
                return True
    
    if method == "auto" or method == "git":
        # Try git-lfs
        success = download_with_git_lfs(dataset_url, output_dir)
        if success:
            return True
    
    if method == "auto" or method == "python":
        # Try Python API
        success = download_with_python_api(dataset_name, output_dir)
        if success:
            return True
    
    if not success:
        logger.error(
            f"\nFailed to download {dataset_name}\n"
            f"Please try manually:\n"
            f"1. Install git-lfs: git lfs install\n"
            f"2. Clone: git clone {dataset_url} {output_dir}\n"
            f"OR\n"
            f"3. Use browser: {dataset_url}\n"
        )
    
    return success


def main():
    parser = argparse.ArgumentParser(description="Download MaLLaM datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        default="malaysia-ai/mosaic-combine-all",
        help="Dataset name on HuggingFace"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./mosaic-combine-all",
        help="Output directory"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["auto", "cli", "git", "python"],
        default="auto",
        help="Download method"
    )
    parser.add_argument(
        "--download-all",
        action="store_true",
        help="Download all MaLLaM datasets"
    )
    
    args = parser.parse_args()
    
    if args.download_all:
        # Download all major datasets
        datasets = [
            ("malaysia-ai/mosaic-combine-all", "./data/mosaic-combine-all"),
            ("malaysia-ai/bpe-tokenizer", "./data/bpe-tokenizer"),
            ("mesolitica/malaysian-ultrachat", "./data/malaysian-ultrachat"),
        ]
        
        for dataset_name, output_dir in datasets:
            logger.info(f"\nDownloading {dataset_name}...")
            success = download_dataset(dataset_name, output_dir, args.method)
            if not success:
                logger.error(f"Failed to download {dataset_name}")
    else:
        # Download single dataset
        success = download_dataset(args.dataset, args.output_dir, args.method)
        
        if success:
            logger.info("\nDownload completed successfully!")
            
            # Verify if it's a MosaicML dataset
            if "mosaic" in args.dataset:
                verify_mosaic_dataset(args.output_dir)
        else:
            logger.error("\nDownload failed!")
            sys.exit(1)


if __name__ == "__main__":
    main()