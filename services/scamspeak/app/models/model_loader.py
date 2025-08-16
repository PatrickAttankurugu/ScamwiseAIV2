"""
ScamSpeak Model Loader
"""
import torch
import json
import os
from pathlib import Path
from transformers import AutoTokenizer
from typing import Dict, Any, Tuple
import logging

from .scamspeak_model import ScamSpeakModel
from ..config import settings

logger = logging.getLogger(__name__)

class ModelLoader:
    """Handles loading of ScamSpeak model and tokenizer"""
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path or settings.model_path
        self.device = self._get_device()
        self.model = None
        self.tokenizer = None
        self.config = None
        self.metrics = None
        
    def _get_device(self) -> torch.device:
        """Determine the best device to use"""
        if settings.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
                logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
            else:
                device = torch.device("cpu")
                logger.info("Using CPU device")
        else:
            device = torch.device(settings.device)
            logger.info(f"Using specified device: {device}")
        
        return device
    
    def load_config(self) -> Dict[str, Any]:
        """Load model configuration"""
        config_path = Path(self.model_path) / "config.json"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            logger.info("Model configuration loaded successfully")
            return config
            
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
    
    def load_metrics(self) -> Dict[str, Any]:
        """Load model performance metrics"""
        metrics_path = Path(self.model_path) / "metrics.json"
        
        if not metrics_path.exists():
            logger.warning(f"Metrics file not found: {metrics_path}")
            return {}
        
        try:
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            logger.info("Model metrics loaded successfully")
            return metrics
            
        except Exception as e:
            logger.warning(f"Failed to load metrics: {e}")
            return {}
    
    def load_tokenizer(self) -> AutoTokenizer:
        """Load BERT tokenizer"""
        tokenizer_path = Path(self.model_path) / "tokenizer"
        
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
            logger.info("Tokenizer loaded successfully")
            return tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise
    
    def load_model(self, config: Dict[str, Any]) -> ScamSpeakModel:
        """Load the trained ScamSpeak model"""
        model_file = Path(self.model_path) / "model.pt"
        
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        try:
            # Initialize model architecture
            model = ScamSpeakModel(config)
            
            # Load trained weights
            checkpoint = torch.load(model_file, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                logger.info("Loaded model from checkpoint format")
            else:
                model.load_state_dict(checkpoint)
                logger.info("Loaded model from state dict format")
            
            # Move to device and set to eval mode
            model.to(self.device)
            model.eval()
            
            logger.info(f"Model loaded successfully on {self.device}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def load_all(self) -> Tuple[ScamSpeakModel, AutoTokenizer, Dict[str, Any], Dict[str, Any]]:
        """Load model, tokenizer, config, and metrics"""
        logger.info("Loading ScamSpeak model components...")
        
        try:
            # Load configuration
            self.config = self.load_config()
            
            # Load metrics
            self.metrics = self.load_metrics()
            
            # Load tokenizer
            self.tokenizer = self.load_tokenizer()
            
            # Load model
            self.model = self.load_model(self.config)
            
            logger.info("All model components loaded successfully")
            
            return self.model, self.tokenizer, self.config, self.metrics
            
        except Exception as e:
            logger.error(f"Failed to load model components: {e}")
            raise
    
    def validate_model(self) -> bool:
        """Validate that the model is working correctly"""
        if not all([self.model, self.tokenizer, self.config]):
            logger.error("Model components not loaded")
            return False
        
        try:
            # Test forward pass with dummy input
            test_text = "This is a test message"
            
            encoding = self.tokenizer(
                test_text,
                truncation=True,
                padding='max_length',
                max_length=self.config.get('max_sequence_length', 128),
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask)
                
            if outputs.shape == (1, 2):  # Binary classification
                logger.info("Model validation successful")
                return True
            else:
                logger.error(f"Unexpected output shape: {outputs.shape}")
                return False
                
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return False

# Global model loader instance
model_loader = ModelLoader()