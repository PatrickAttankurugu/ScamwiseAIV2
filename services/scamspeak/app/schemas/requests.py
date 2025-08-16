"""
Request schemas for ScamSpeak API
"""
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from enum import Enum

class AnalysisLevel(str, Enum):
    """Analysis detail levels"""
    BASIC = "basic"
    DETAILED = "detailed"
    FULL = "full"

class PredictionRequest(BaseModel):
    """Single text prediction request"""
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Text message to analyze for spam detection"
    )
    include_features: bool = Field(
        default=True,
        description="Whether to include SMS feature analysis"
    )
    include_preprocessing: bool = Field(
        default=False,
        description="Whether to include preprocessing steps"
    )
    analysis_level: AnalysisLevel = Field(
        default=AnalysisLevel.DETAILED,
        description="Level of analysis detail"
    )
    
    @validator('text')
    def validate_text(cls, v):
        if not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()
    
    class Config:
        schema_extra = {
            "example": {
                "text": "Congratulations! You've won £1000! Call now to claim your prize!",
                "include_features": True,
                "include_preprocessing": False,
                "analysis_level": "detailed"
            }
        }

class BatchPredictionRequest(BaseModel):
    """Batch text prediction request"""
    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=50,
        description="List of text messages to analyze"
    )
    include_features: bool = Field(
        default=True,
        description="Whether to include SMS feature analysis"
    )
    include_preprocessing: bool = Field(
        default=False,
        description="Whether to include preprocessing steps"
    )
    analysis_level: AnalysisLevel = Field(
        default=AnalysisLevel.BASIC,
        description="Level of analysis detail"
    )
    
    @validator('texts')
    def validate_texts(cls, v):
        if not v:
            raise ValueError("Texts list cannot be empty")
        
        cleaned_texts = []
        for i, text in enumerate(v):
            if not isinstance(text, str):
                raise ValueError(f"Text at index {i} must be a string")
            
            cleaned_text = text.strip()
            if not cleaned_text:
                raise ValueError(f"Text at index {i} cannot be empty")
            
            if len(cleaned_text) > 1000:
                raise ValueError(f"Text at index {i} exceeds maximum length of 1000 characters")
            
            cleaned_texts.append(cleaned_text)
        
        return cleaned_texts
    
    class Config:
        schema_extra = {
            "example": {
                "texts": [
                    "Free entry in 2 a wkly comp to win FA Cup final tkts",
                    "Hey, are you free for dinner tonight?",
                    "URGENT! Your account will be closed. Click here now!"
                ],
                "include_features": True,
                "include_preprocessing": False,
                "analysis_level": "basic"
            }
        }

class HealthCheckRequest(BaseModel):
    """Health check request"""
    include_model_info: bool = Field(
        default=False,
        description="Whether to include detailed model information"
    )
    test_prediction: bool = Field(
        default=True,
        description="Whether to test model prediction"
    )

class ModelInfoRequest(BaseModel):
    """Model information request"""
    include_metrics: bool = Field(
        default=True,
        description="Whether to include performance metrics"
    )
    include_config: bool = Field(
        default=True,
        description="Whether to include model configuration"
    )