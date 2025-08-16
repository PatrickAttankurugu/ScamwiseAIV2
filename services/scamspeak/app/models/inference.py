"""
ScamSpeak Inference Engine
"""
import torch
import torch.nn.functional as F
import time
from typing import Dict, List, Any, Optional
import logging

from .model_loader import model_loader
from .preprocessing import preprocessor
from ..config import settings

logger = logging.getLogger(__name__)

class ScamSpeakInference:
    """Handles model inference for spam detection"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.config = None
        self.metrics = None
        self.device = None
        self.is_loaded = False
        
    def load_model(self):
        """Load model components"""
        try:
            logger.info("Loading ScamSpeak model for inference...")
            
            self.model, self.tokenizer, self.config, self.metrics = model_loader.load_all()
            self.device = model_loader.device
            self.is_loaded = True
            
            # Validate model
            if not model_loader.validate_model():
                raise RuntimeError("Model validation failed")
            
            logger.info("Model loaded and validated successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.is_loaded = False
            raise
    
    def predict_single(self, text: str, include_features: bool = True) -> Dict[str, Any]:
        """Make prediction on single text"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        try:
            # Preprocess text
            preprocessing_result = preprocessor.preprocess(text, extract_features=include_features)
            processed_text = preprocessing_result['processed_text']
            
            # Tokenize
            encoding = self.tokenizer(
                processed_text,
                truncation=True,
                padding='max_length',
                max_length=self.config.get('max_sequence_length', 128),
                return_tensors='pt'
            )
            
            # Move to device
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask)
                probabilities = F.softmax(outputs, dim=1)
                prediction = torch.argmax(outputs, dim=1).item()
                confidence = torch.max(probabilities, dim=1).values.item()
                spam_probability = probabilities[0][1].item()
                ham_probability = probabilities[0][0].item()
            
            inference_time = time.time() - start_time
            
            # Prepare result
            result = {
                'prediction': {
                    'label': 'spam' if prediction == 1 else 'ham',
                    'confidence': float(confidence),
                    'spam_probability': float(spam_probability),
                    'ham_probability': float(ham_probability),
                    'is_spam': prediction == 1
                },
                'text_analysis': {
                    'original_text': text,
                    'processed_text': processed_text,
                    'text_length': len(text),
                    'processed_length': len(processed_text)
                },
                'performance': {
                    'inference_time_ms': inference_time * 1000,
                    'model_version': self.config.get('base_model', 'unknown'),
                    'device': str(self.device)
                }
            }
            
            # Add features if requested
            if include_features and 'features' in preprocessing_result:
                result['features'] = preprocessing_result['features']
            
            # Add preprocessing steps if available
            if 'preprocessing_steps' in preprocessing_result:
                result['preprocessing'] = preprocessing_result['preprocessing_steps']
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed for text: {text[:50]}... Error: {e}")
            return {
                'prediction': {
                    'label': 'error',
                    'confidence': 0.0,
                    'spam_probability': 0.0,
                    'ham_probability': 0.0,
                    'is_spam': False
                },
                'text_analysis': {
                    'original_text': text,
                    'processed_text': text,
                    'text_length': len(text),
                    'processed_length': len(text)
                },
                'performance': {
                    'inference_time_ms': (time.time() - start_time) * 1000,
                    'model_version': 'error',
                    'device': str(self.device) if self.device else 'unknown'
                },
                'error': str(e)
            }
    
    def predict_batch(self, texts: List[str], include_features: bool = True) -> List[Dict[str, Any]]:
        """Make predictions on batch of texts"""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if len(texts) > settings.batch_size:
            raise ValueError(f"Batch size {len(texts)} exceeds maximum {settings.batch_size}")
        
        results = []
        batch_start_time = time.time()
        
        try:
            # Process all texts
            for text in texts:
                result = self.predict_single(text, include_features)
                results.append(result)
            
            batch_time = time.time() - batch_start_time
            
            # Add batch metadata
            batch_metadata = {
                'batch_size': len(texts),
                'total_batch_time_ms': batch_time * 1000,
                'average_time_per_text_ms': (batch_time * 1000) / len(texts),
                'successful_predictions': sum(1 for r in results if 'error' not in r),
                'failed_predictions': sum(1 for r in results if 'error' in r)
            }
            
            return {
                'results': results,
                'batch_metadata': batch_metadata
            }
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            return {
                'results': [],
                'batch_metadata': {
                    'batch_size': len(texts),
                    'total_batch_time_ms': (time.time() - batch_start_time) * 1000,
                    'successful_predictions': 0,
                    'failed_predictions': len(texts),
                    'error': str(e)
                }
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and metrics"""
        if not self.is_loaded:
            return {'error': 'Model not loaded'}
        
        info = {
            'model': {
                'name': settings.model_name,
                'version': '2.0.0',
                'base_model': self.config.get('base_model', 'unknown'),
                'max_sequence_length': self.config.get('max_sequence_length', 128),
                'device': str(self.device),
                'parameters': self.model.get_model_info() if hasattr(self.model, 'get_model_info') else {}
            },
            'performance_metrics': self.metrics or {},
            'preprocessing': {
                'abbreviation_expansion': True,
                'pattern_normalization': True,
                'feature_extraction': True
            },
            'capabilities': {
                'single_prediction': True,
                'batch_prediction': True,
                'feature_extraction': True,
                'real_time': True
            }
        }
        
        return info
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check"""
        try:
            if not self.is_loaded:
                return {
                    'status': 'unhealthy',
                    'reason': 'Model not loaded',
                    'timestamp': time.time()
                }
            
            # Test prediction
            test_result = self.predict_single("This is a test message", include_features=False)
            
            if 'error' in test_result:
                return {
                    'status': 'unhealthy',
                    'reason': f"Model prediction failed: {test_result['error']}",
                    'timestamp': time.time()
                }
            
            return {
                'status': 'healthy',
                'model_loaded': True,
                'inference_time_ms': test_result['performance']['inference_time_ms'],
                'device': str(self.device),
                'timestamp': time.time()
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'reason': str(e),
                'timestamp': time.time()
            }

# Global inference engine
inference_engine = ScamSpeakInference()