"""
Response schemas for ScamSpeak API
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from enum import Enum

class PredictionLabel(str, Enum):
    """Prediction labels"""
    HAM = "ham"
    SPAM = "spam"
    ERROR = "error"

class HealthStatus(str, Enum):
    """Health status values"""
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    DEGRADED = "degraded"

class PredictionResult(BaseModel):
    """Single prediction result"""
    label: PredictionLabel = Field(description="Predicted label (ham/spam/error)")
    confidence: float = Field(description="Prediction confidence (0.0-1.0)")
    spam_probability: float = Field(description="Probability of being spam (0.0-1.0)")
    ham_probability: float = Field(description="Probability of being ham (0.0-1.0)")
    is_spam: bool = Field(description="Boolean indicator if message is spam")

class TextAnalysis(BaseModel):
    """Text analysis information"""
    original_text: str = Field(description="Original input text")
    processed_text: str = Field(description="Preprocessed text")
    text_length: int = Field(description="Original text length in characters")
    processed_length: int = Field(description="Processed text length in characters")

class Performance(BaseModel):
    """Performance metrics"""
    inference_time_ms: float = Field(description="Inference time in milliseconds")
    model_version: str = Field(description="Model version used")
    device: str = Field(description="Device used for inference")

class SMSFeatures(BaseModel):
    """SMS-specific features"""
    char_count: int = Field(description="Character count")
    word_count: int = Field(description="Word count")
    exclamation_count: int = Field(description="Number of exclamation marks")
    question_count: int = Field(description="Number of question marks")
    caps_ratio: float = Field(description="Ratio of capital letters")
    has_phone: bool = Field(description="Contains phone number")
    has_url: bool = Field(description="Contains URL")
    has_currency: bool = Field(description="Contains currency amount")
    urgency_word_count: int = Field(description="Number of urgency words")
    scam_word_count: int = Field(description="Number of scam indicator words")
    cta_word_count: int = Field(description="Number of call-to-action words")
    urgency_density: float = Field(description="Urgency words per total words")
    scam_density: float = Field(description="Scam words per total words")
    cta_density: float = Field(description="CTA words per total words")

class PreprocessingSteps(BaseModel):
    """Preprocessing steps information"""
    cleaned: str = Field(description="Text after cleaning")
    expanded: str = Field(description="Text after abbreviation expansion")
    normalized: str = Field(description="Text after pattern normalization")

class PredictionResponse(BaseModel):
    """Single prediction response"""
    prediction: PredictionResult
    text_analysis: TextAnalysis
    performance: Performance
    features: Optional[SMSFeatures] = None
    preprocessing: Optional[PreprocessingSteps] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": {
                    "label": "spam",
                    "confidence": 0.95,
                    "spam_probability": 0.95,
                    "ham_probability": 0.05,
                    "is_spam": True
                },
                "text_analysis": {
                    "original_text": "Congratulations! You've won £1000!",
                    "processed_text": "congratulations you have won CURRENCY_AMOUNT",
                    "text_length": 34,
                    "processed_length": 42
                },
                "performance": {
                    "inference_time_ms": 45.2,
                    "model_version": "bert-base-uncased",
                    "device": "cuda"
                },
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }

class BatchMetadata(BaseModel):
    """Batch processing metadata"""
    batch_size: int = Field(description="Number of texts in batch")
    total_batch_time_ms: float = Field(description="Total batch processing time")
    average_time_per_text_ms: float = Field(description="Average time per text")
    successful_predictions: int = Field(description="Number of successful predictions")
    failed_predictions: int = Field(description="Number of failed predictions")
    error: Optional[str] = None

class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    results: List[PredictionResponse]
    batch_metadata: BatchMetadata
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ModelInfo(BaseModel):
    """Model information"""
    name: str = Field(description="Model name")
    version: str = Field(description="Model version")
    base_model: str = Field(description="Base model architecture")
    max_sequence_length: int = Field(description="Maximum sequence length")
    device: str = Field(description="Current device")
    parameters: Dict[str, Any] = Field(description="Model parameters info")

class PerformanceMetrics(BaseModel):
    """Model performance metrics"""
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    false_positive_rate: Optional[float] = None
    inference_time_ms: Optional[float] = None

class Capabilities(BaseModel):
    """Model capabilities"""
    single_prediction: bool = True
    batch_prediction: bool = True
    feature_extraction: bool = True
    real_time: bool = True

class ModelInfoResponse(BaseModel):
    """Model information response"""
    model: ModelInfo
    performance_metrics: PerformanceMetrics
    preprocessing: Dict[str, bool]
    capabilities: Capabilities
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: HealthStatus
    model_loaded: bool = Field(description="Whether model is loaded")
    inference_time_ms: Optional[float] = None
    device: Optional[str] = None
    reason: Optional[str] = None
    model_info: Optional[ModelInfoResponse] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class ErrorResponse(BaseModel):
    """Error response"""
    error: str = Field(description="Error message")
    error_type: str = Field(description="Type of error")
    details: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)