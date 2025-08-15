"""
Deployment Manager for Qwen-MaLLaM models
Handles FTP uploads and B200s server deployment
"""

import os
import sys
import json
import ftplib
import paramiko
import tarfile
import hashlib
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime
import logging
from tqdm import tqdm
import yaml
from dataclasses import dataclass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class DeploymentConfig:
    """Configuration for deployment"""
    # FTP settings
    ftp_host: Optional[str] = None
    ftp_port: int = 21
    ftp_username: Optional[str] = None
    ftp_password: Optional[str] = None
    ftp_remote_dir: str = "/models"
    ftp_use_ssl: bool = False
    
    # SSH/SFTP settings for B200s
    ssh_host: Optional[str] = None
    ssh_port: int = 22
    ssh_username: Optional[str] = None
    ssh_password: Optional[str] = None
    ssh_key_file: Optional[str] = None
    ssh_remote_dir: str = "/workspace/models"
    
    # General settings
    compress_before_upload: bool = True
    verify_checksum: bool = True
    max_retries: int = 3
    chunk_size: int = 1024 * 1024  # 1MB chunks


class FTPDeployer:
    """
    FTP deployment handler
    """
    
    def __init__(self, config: DeploymentConfig):
        """
        Initialize FTP deployer
        
        Args:
            config: Deployment configuration
        """
        self.config = config
        self.ftp = None
    
    def connect(self):
        """Connect to FTP server"""
        try:
            if self.config.ftp_use_ssl:
                self.ftp = ftplib.FTP_TLS()
            else:
                self.ftp = ftplib.FTP()
            
            logger.info(f"Connecting to FTP server {self.config.ftp_host}:{self.config.ftp_port}")
            self.ftp.connect(self.config.ftp_host, self.config.ftp_port)
            self.ftp.login(self.config.ftp_username, self.config.ftp_password)
            
            if self.config.ftp_use_ssl:
                self.ftp.prot_p()  # Enable data connection encryption
            
            logger.info("FTP connection established")
            
            # Change to remote directory
            self._ensure_remote_dir(self.config.ftp_remote_dir)
            
        except Exception as e:
            logger.error(f"Failed to connect to FTP server: {e}")
            raise
    
    def disconnect(self):
        """Disconnect from FTP server"""
        if self.ftp:
            try:
                self.ftp.quit()
            except:
                self.ftp.close()
            logger.info("FTP connection closed")
    
    def _ensure_remote_dir(self, remote_dir: str):
        """
        Ensure remote directory exists
        
        Args:
            remote_dir: Remote directory path
        """
        try:
            self.ftp.cwd(remote_dir)
        except:
            # Directory doesn't exist, create it
            dirs = remote_dir.split('/')
            for i, dir_name in enumerate(dirs):
                if dir_name:
                    partial_path = '/'.join(dirs[:i+1])
                    try:
                        self.ftp.cwd(partial_path)
                    except:
                        self.ftp.mkd(partial_path)
                        self.ftp.cwd(partial_path)
    
    def upload_file(
        self,
        local_path: str,
        remote_name: Optional[str] = None,
        show_progress: bool = True
    ) -> bool:
        """
        Upload file to FTP server
        
        Args:
            local_path: Local file path
            remote_name: Remote file name (uses local name if None)
            show_progress: Show progress bar
            
        Returns:
            Success status
        """
        local_path = Path(local_path)
        
        if not local_path.exists():
            logger.error(f"File not found: {local_path}")
            return False
        
        if remote_name is None:
            remote_name = local_path.name
        
        file_size = local_path.stat().st_size
        
        try:
            with open(local_path, 'rb') as f:
                if show_progress:
                    with tqdm(total=file_size, unit='B', unit_scale=True, desc=remote_name) as pbar:
                        def callback(data):
                            pbar.update(len(data))
                            f.write(data)
                        
                        self.ftp.storbinary(f'STOR {remote_name}', f, callback=callback)
                else:
                    self.ftp.storbinary(f'STOR {remote_name}', f)
            
            logger.info(f"Uploaded {local_path} to {remote_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to upload {local_path}: {e}")
            return False
    
    def upload_directory(
        self,
        local_dir: str,
        remote_dir: Optional[str] = None,
        compress: bool = True
    ) -> bool:
        """
        Upload directory to FTP server
        
        Args:
            local_dir: Local directory path
            remote_dir: Remote directory name
            compress: Compress before uploading
            
        Returns:
            Success status
        """
        local_dir = Path(local_dir)
        
        if not local_dir.exists():
            logger.error(f"Directory not found: {local_dir}")
            return False
        
        if remote_dir is None:
            remote_dir = local_dir.name
        
        if compress:
            # Compress directory
            archive_path = local_dir.parent / f"{local_dir.name}.tar.gz"
            logger.info(f"Compressing {local_dir} to {archive_path}")
            
            with tarfile.open(archive_path, "w:gz") as tar:
                tar.add(local_dir, arcname=local_dir.name)
            
            # Upload archive
            success = self.upload_file(archive_path, f"{remote_dir}.tar.gz")
            
            # Clean up
            archive_path.unlink()
            
            return success
        else:
            # Upload files individually
            self._ensure_remote_dir(f"{self.config.ftp_remote_dir}/{remote_dir}")
            
            for file_path in local_dir.rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(local_dir)
                    remote_path = f"{remote_dir}/{relative_path}".replace("\\", "/")
                    
                    # Ensure parent directory exists
                    remote_parent = str(Path(remote_path).parent)
                    if remote_parent != ".":
                        self._ensure_remote_dir(f"{self.config.ftp_remote_dir}/{remote_parent}")
                    
                    if not self.upload_file(file_path, remote_path, show_progress=False):
                        return False
            
            return True


class B200sDeployer:
    """
    B200s server deployment handler using SSH/SFTP
    """
    
    def __init__(self, config: DeploymentConfig):
        """
        Initialize B200s deployer
        
        Args:
            config: Deployment configuration
        """
        self.config = config
        self.ssh = None
        self.sftp = None
    
    def connect(self):
        """Connect to B200s server via SSH"""
        try:
            self.ssh = paramiko.SSHClient()
            self.ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            
            logger.info(f"Connecting to B200s server {self.config.ssh_host}:{self.config.ssh_port}")
            
            if self.config.ssh_key_file:
                # Use SSH key
                self.ssh.connect(
                    hostname=self.config.ssh_host,
                    port=self.config.ssh_port,
                    username=self.config.ssh_username,
                    key_filename=self.config.ssh_key_file
                )
            else:
                # Use password
                self.ssh.connect(
                    hostname=self.config.ssh_host,
                    port=self.config.ssh_port,
                    username=self.config.ssh_username,
                    password=self.config.ssh_password
                )
            
            self.sftp = self.ssh.open_sftp()
            logger.info("SSH/SFTP connection established")
            
            # Ensure remote directory exists
            self._ensure_remote_dir(self.config.ssh_remote_dir)
            
        except Exception as e:
            logger.error(f"Failed to connect to B200s server: {e}")
            raise
    
    def disconnect(self):
        """Disconnect from B200s server"""
        if self.sftp:
            self.sftp.close()
        if self.ssh:
            self.ssh.close()
        logger.info("SSH connection closed")
    
    def _ensure_remote_dir(self, remote_dir: str):
        """
        Ensure remote directory exists
        
        Args:
            remote_dir: Remote directory path
        """
        try:
            self.sftp.stat(remote_dir)
        except FileNotFoundError:
            # Create directory recursively
            dirs = remote_dir.split('/')
            current_path = ""
            
            for dir_name in dirs:
                if dir_name:
                    current_path += f"/{dir_name}"
                    try:
                        self.sftp.stat(current_path)
                    except FileNotFoundError:
                        self.sftp.mkdir(current_path)
    
    def upload_file(
        self,
        local_path: str,
        remote_path: Optional[str] = None,
        show_progress: bool = True
    ) -> bool:
        """
        Upload file to B200s server
        
        Args:
            local_path: Local file path
            remote_path: Remote file path
            show_progress: Show progress bar
            
        Returns:
            Success status
        """
        local_path = Path(local_path)
        
        if not local_path.exists():
            logger.error(f"File not found: {local_path}")
            return False
        
        if remote_path is None:
            remote_path = f"{self.config.ssh_remote_dir}/{local_path.name}"
        elif not remote_path.startswith("/"):
            remote_path = f"{self.config.ssh_remote_dir}/{remote_path}"
        
        try:
            file_size = local_path.stat().st_size
            
            if show_progress:
                with tqdm(total=file_size, unit='B', unit_scale=True, desc=local_path.name) as pbar:
                    def callback(transferred, total):
                        pbar.n = transferred
                        pbar.refresh()
                    
                    self.sftp.put(str(local_path), remote_path, callback=callback)
            else:
                self.sftp.put(str(local_path), remote_path)
            
            logger.info(f"Uploaded {local_path} to {remote_path}")
            
            # Verify checksum if enabled
            if self.config.verify_checksum:
                if self._verify_checksum(local_path, remote_path):
                    logger.info("Checksum verification passed")
                else:
                    logger.error("Checksum verification failed")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to upload {local_path}: {e}")
            return False
    
    def _verify_checksum(self, local_path: Path, remote_path: str) -> bool:
        """
        Verify file checksum
        
        Args:
            local_path: Local file path
            remote_path: Remote file path
            
        Returns:
            Whether checksums match
        """
        # Calculate local checksum
        local_checksum = self._calculate_checksum(local_path)
        
        # Calculate remote checksum
        stdin, stdout, stderr = self.ssh.exec_command(f"sha256sum {remote_path}")
        remote_output = stdout.read().decode().strip()
        
        if remote_output:
            remote_checksum = remote_output.split()[0]
            return local_checksum == remote_checksum
        
        return False
    
    def _calculate_checksum(self, file_path: Path) -> str:
        """
        Calculate SHA256 checksum of file
        
        Args:
            file_path: File path
            
        Returns:
            Checksum string
        """
        sha256 = hashlib.sha256()
        
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256.update(chunk)
        
        return sha256.hexdigest()
    
    def execute_command(self, command: str) -> Tuple[str, str]:
        """
        Execute command on B200s server
        
        Args:
            command: Command to execute
            
        Returns:
            stdout and stderr
        """
        stdin, stdout, stderr = self.ssh.exec_command(command)
        return stdout.read().decode(), stderr.read().decode()
    
    def setup_environment(self) -> bool:
        """
        Setup environment on B200s server
        
        Returns:
            Success status
        """
        setup_commands = [
            # Create virtual environment
            f"cd {self.config.ssh_remote_dir} && python3 -m venv venv",
            
            # Activate and install requirements
            f"cd {self.config.ssh_remote_dir} && source venv/bin/activate && pip install --upgrade pip",
            f"cd {self.config.ssh_remote_dir} && source venv/bin/activate && pip install -r requirements.txt",
            
            # Setup CUDA environment
            "nvidia-smi",
            
            # Create necessary directories
            f"mkdir -p {self.config.ssh_remote_dir}/logs",
            f"mkdir -p {self.config.ssh_remote_dir}/checkpoints",
            f"mkdir -p {self.config.ssh_remote_dir}/results"
        ]
        
        for cmd in setup_commands:
            logger.info(f"Executing: {cmd}")
            stdout, stderr = self.execute_command(cmd)
            
            if stderr and "error" in stderr.lower():
                logger.error(f"Command failed: {stderr}")
                return False
            
            if stdout:
                logger.info(f"Output: {stdout[:200]}")
        
        return True
    
    def start_training(
        self,
        script_name: str,
        config_file: str,
        use_screen: bool = True
    ) -> bool:
        """
        Start training on B200s server
        
        Args:
            script_name: Training script name
            config_file: Configuration file
            use_screen: Use screen for persistent session
            
        Returns:
            Success status
        """
        if use_screen:
            # Start in screen session
            session_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            command = f"screen -dmS {session_name} bash -c 'cd {self.config.ssh_remote_dir} && source venv/bin/activate && python {script_name} --config {config_file}'"
            
            logger.info(f"Starting training in screen session: {session_name}")
        else:
            # Start directly
            command = f"cd {self.config.ssh_remote_dir} && source venv/bin/activate && nohup python {script_name} --config {config_file} > training.log 2>&1 &"
        
        stdout, stderr = self.execute_command(command)
        
        if stderr:
            logger.error(f"Failed to start training: {stderr}")
            return False
        
        logger.info("Training started successfully")
        
        if use_screen:
            logger.info(f"To attach to session: screen -r {session_name}")
        
        return True


class DeploymentManager:
    """
    Main deployment manager
    """
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize deployment manager
        
        Args:
            config_file: Configuration file path
        """
        self.config = self._load_config(config_file)
        self.ftp_deployer = None
        self.b200s_deployer = None
        
        if self.config.ftp_host:
            self.ftp_deployer = FTPDeployer(self.config)
        
        if self.config.ssh_host:
            self.b200s_deployer = B200sDeployer(self.config)
    
    def _load_config(self, config_file: Optional[str]) -> DeploymentConfig:
        """
        Load configuration from file or environment
        
        Args:
            config_file: Configuration file path
            
        Returns:
            Deployment configuration
        """
        config_dict = {}
        
        # Load from file if provided
        if config_file and Path(config_file).exists():
            with open(config_file, 'r') as f:
                if config_file.endswith('.json'):
                    config_dict = json.load(f)
                elif config_file.endswith('.yaml') or config_file.endswith('.yml'):
                    config_dict = yaml.safe_load(f)
        
        # Override with environment variables
        env_mapping = {
            'FTP_HOST': 'ftp_host',
            'FTP_USERNAME': 'ftp_username',
            'FTP_PASSWORD': 'ftp_password',
            'SSH_HOST': 'ssh_host',
            'SSH_USERNAME': 'ssh_username',
            'SSH_PASSWORD': 'ssh_password',
            'SSH_KEY_FILE': 'ssh_key_file'
        }
        
        for env_key, config_key in env_mapping.items():
            if env_key in os.environ:
                config_dict[config_key] = os.environ[env_key]
        
        return DeploymentConfig(**config_dict)
    
    def deploy_model(
        self,
        model_path: str,
        deployment_type: str = "both",
        model_name: Optional[str] = None
    ) -> bool:
        """
        Deploy model to servers
        
        Args:
            model_path: Local model path
            deployment_type: "ftp", "b200s", or "both"
            model_name: Model name for remote
            
        Returns:
            Success status
        """
        success = True
        
        if model_name is None:
            model_name = Path(model_path).name
        
        # Deploy to FTP
        if deployment_type in ["ftp", "both"] and self.ftp_deployer:
            logger.info("Deploying to FTP server")
            self.ftp_deployer.connect()
            
            try:
                if Path(model_path).is_dir():
                    success = self.ftp_deployer.upload_directory(
                        model_path,
                        model_name,
                        compress=self.config.compress_before_upload
                    )
                else:
                    success = self.ftp_deployer.upload_file(model_path, model_name)
            finally:
                self.ftp_deployer.disconnect()
        
        # Deploy to B200s
        if deployment_type in ["b200s", "both"] and self.b200s_deployer:
            logger.info("Deploying to B200s server")
            self.b200s_deployer.connect()
            
            try:
                if Path(model_path).is_dir():
                    # Upload all files in directory
                    for file_path in Path(model_path).rglob("*"):
                        if file_path.is_file():
                            relative_path = file_path.relative_to(model_path)
                            remote_path = f"{model_name}/{relative_path}".replace("\\", "/")
                            
                            if not self.b200s_deployer.upload_file(file_path, remote_path):
                                success = False
                                break
                else:
                    success = self.b200s_deployer.upload_file(model_path, model_name)
                
                if success:
                    # Setup environment if needed
                    self.b200s_deployer.setup_environment()
                    
            finally:
                self.b200s_deployer.disconnect()
        
        return success
    
    def deploy_and_start_training(
        self,
        project_path: str,
        script_name: str,
        config_file: str
    ) -> bool:
        """
        Deploy project and start training on B200s
        
        Args:
            project_path: Local project path
            script_name: Training script to run
            config_file: Configuration file
            
        Returns:
            Success status
        """
        if not self.b200s_deployer:
            logger.error("B200s configuration not provided")
            return False
        
        logger.info("Deploying project to B200s")
        self.b200s_deployer.connect()
        
        try:
            # Upload project files
            project_path = Path(project_path)
            
            for file_path in project_path.rglob("*"):
                if file_path.is_file() and not any(part.startswith('.') for part in file_path.parts):
                    relative_path = file_path.relative_to(project_path)
                    remote_path = str(relative_path).replace("\\", "/")
                    
                    if not self.b200s_deployer.upload_file(file_path, remote_path, show_progress=False):
                        return False
            
            # Setup environment
            if not self.b200s_deployer.setup_environment():
                return False
            
            # Start training
            if not self.b200s_deployer.start_training(script_name, config_file):
                return False
            
            logger.info("Deployment and training started successfully")
            return True
            
        finally:
            self.b200s_deployer.disconnect()


def main():
    """Main deployment script"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Deploy Qwen-MaLLaM models")
    parser.add_argument("--config", type=str, help="Deployment configuration file")
    parser.add_argument("--model", type=str, required=True, help="Model path to deploy")
    parser.add_argument("--type", type=str, default="both", choices=["ftp", "b200s", "both"],
                       help="Deployment type")
    parser.add_argument("--name", type=str, help="Remote model name")
    parser.add_argument("--start-training", action="store_true", help="Start training after deployment")
    parser.add_argument("--script", type=str, help="Training script to run")
    parser.add_argument("--training-config", type=str, help="Training configuration file")
    
    args = parser.parse_args()
    
    # Initialize deployment manager
    manager = DeploymentManager(args.config)
    
    if args.start_training and args.script and args.training_config:
        # Deploy and start training
        success = manager.deploy_and_start_training(
            args.model,
            args.script,
            args.training_config
        )
    else:
        # Just deploy model
        success = manager.deploy_model(
            args.model,
            args.type,
            args.name
        )
    
    if success:
        logger.info("Deployment completed successfully")
    else:
        logger.error("Deployment failed")
        sys.exit(1)


if __name__ == "__main__":
    main()