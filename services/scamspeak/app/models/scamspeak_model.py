"""
ScamSpeak Model Architecture
"""
import torch
import torch.nn as nn
from transformers import AutoModel
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class ScamSpeakModel(nn.Module):
    """ScamSpeak BERT-based spam detection model"""
    
    def __init__(self, config: Dict[str, Any]):
        super(ScamSpeakModel, self).__init__()
        self.config = config
        
        # Load BERT backbone
        try:
            self.bert = AutoModel.from_pretrained(
                config['base_model'],
                output_hidden_states=False,
                output_attentions=False
            )
            logger.info(f"Loaded BERT model: {config['base_model']}")
        except Exception as e:
            logger.error(f"Failed to load BERT model: {e}")
            raise
        
        hidden_size = self.bert.config.hidden_size
        dropout_rate = config.get('dropout_rate', 0.3)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 2)  # Binary: [ham, spam]
        )
        
        # Initialize classifier weights
        self._init_classifier_weights()
        
    def _init_classifier_weights(self):
        """Initialize classifier weights"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, 0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Forward pass"""
        try:
            # Get BERT outputs
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # Use pooled output
            pooled_output = outputs.pooler_output
            
            # Classification
            logits = self.classifier(pooled_output)
            
            return logits
            
        except Exception as e:
            logger.error(f"Model forward pass failed: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "base_model": self.config.get('base_model', 'unknown'),
            "hidden_size": self.bert.config.hidden_size,
            "max_sequence_length": self.config.get('max_sequence_length', 128)
        }