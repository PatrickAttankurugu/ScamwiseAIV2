"""
Prediction Service for ScamSpeak
"""
import asyncio
import time
from typing import Dict, List, Any
import logging

from ..models.inference import inference_engine
from ..schemas.requests import PredictionRequest, BatchPredictionRequest, AnalysisLevel
from ..schemas.responses import (
    PredictionResponse, BatchPredictionResponse, PredictionResult,
    TextAnalysis, Performance, SMSFeatures, PreprocessingSteps
)
from ..config import settings

logger = logging.getLogger(__name__)

class PredictionService:
    """Service for handling spam predictions"""
    
    def __init__(self):
        self.request_count = 0
        self.total_inference_time = 0.0
        self.start_time = time.time()
    
    async def predict_single(self, request: PredictionRequest) -> PredictionResponse:
        """Handle single text prediction"""
        start_time = time.time()
        
        try:
            # Adjust feature inclusion based on analysis level
            include_features = self._should_include_features(request.analysis_level, request.include_features)
            
            # Get prediction from inference engine
            result = inference_engine.predict_single(
                text=request.text,
                include_features=include_features
            )
            
            # Update metrics
            self.request_count += 1
            inference_time = time.time() - start_time
            self.total_inference_time += inference_time
            
            # Convert to response format
            response = self._convert_to_response(
                result, 
                request.analysis_level,
                request.include_preprocessing
            )
            
            logger.info(f"Single prediction completed in {inference_time*1000:.1f}ms")
            return response
            
        except Exception as e:
            logger.error(f"Single prediction failed: {e}")
            raise
    
    async def predict_batch(self, request: BatchPredictionRequest) -> BatchPredictionResponse:
        """Handle batch text prediction"""
        start_time = time.time()
        
        try:
            # Adjust feature inclusion based on analysis level
            include_features = self._should_include_features(request.analysis_level, request.include_features)
            
            # Get batch prediction from inference engine
            batch_result = inference_engine.predict_batch(
                texts=request.texts,
                include_features=include_features
            )
            
            # Update metrics
            self.request_count += len(request.texts)
            batch_time = time.time() - start_time
            self.total_inference_time += batch_time
            
            # Convert results to response format
            responses = []
            for result in batch_result['results']:
                response = self._convert_to_response(
                    result,
                    request.analysis_level,
                    request.include_preprocessing
                )
                responses.append(response)
            
            # Create batch response
            batch_response = BatchPredictionResponse(
                results=responses,
                batch_metadata=batch_result['batch_metadata']
            )
            
            logger.info(f"Batch prediction completed for {len(request.texts)} texts in {batch_time*1000:.1f}ms")
            return batch_response
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            raise
    
    def _should_include_features(self, analysis_level: AnalysisLevel, requested: bool) -> bool:
        """Determine if features should be included based on analysis level"""
        if analysis_level == AnalysisLevel.BASIC:
            return False
        elif analysis_level == AnalysisLevel.DETAILED:
            return requested
        elif analysis_level == AnalysisLevel.FULL:
            return True
        return requested
    
    def _convert_to_response(
        self, 
        result: Dict[str, Any], 
        analysis_level: AnalysisLevel,
        include_preprocessing: bool
    ) -> PredictionResponse:
        """Convert inference result to response format"""
        
        # Create prediction result
        prediction = PredictionResult(**result['prediction'])
        
        # Create text analysis
        text_analysis = TextAnalysis(**result['text_analysis'])
        
        # Create performance info
        performance = Performance(**result['performance'])
        
        # Include features based on analysis level
        features = None
        if 'features' in result and analysis_level in [AnalysisLevel.DETAILED, AnalysisLevel.FULL]:
            features = SMSFeatures(**result['features'])
        
        # Include preprocessing if requested
        preprocessing = None
        if include_preprocessing and 'preprocessing' in result:
            preprocessing = PreprocessingSteps(**result['preprocessing'])
        
        # Include error if present
        error = result.get('error')
        
        return PredictionResponse(
            prediction=prediction,
            text_analysis=text_analysis,
            performance=performance,
            features=features,
            preprocessing=preprocessing,
            error=error
        )
    
    def get_service_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        uptime = time.time() - self.start_time
        avg_inference_time = (self.total_inference_time / self.request_count) if self.request_count > 0 else 0
        
        return {
            'total_requests': self.request_count,
            'total_inference_time_ms': self.total_inference_time * 1000,
            'average_inference_time_ms': avg_inference_time * 1000,
            'uptime_seconds': uptime,
            'requests_per_second': self.request_count / uptime if uptime > 0 else 0,
            'model_loaded': inference_engine.is_loaded
        }

# Global prediction service
prediction_service = PredictionService()