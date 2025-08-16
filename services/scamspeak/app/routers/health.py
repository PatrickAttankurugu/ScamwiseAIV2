"""
Health check endpoints for ScamSpeak API
"""
from fastapi import APIRouter, HTTPException
import logging

from ..schemas.responses import HealthCheckResponse, ModelInfoResponse
from ..models.inference import inference_engine
from ..services.prediction_service import prediction_service
from ..services.cache_service import cache_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])

@router.get(
    "/",
    response_model=HealthCheckResponse,
    summary="Basic health check",
    description="Check if the service is running and healthy"
)
async def health_check():
    """Basic health check endpoint"""
    try:
        health_result = inference_engine.health_check()
        
        return HealthCheckResponse(**health_result)
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Service unhealthy: {str(e)}"
        )

@router.get(
    "/detailed",
    response_model=HealthCheckResponse,
    summary="Detailed health check",
    description="Comprehensive health check with model information"
)
async def detailed_health_check():
    """Detailed health check with model info"""
    try:
        # Basic health check
        health_result = inference_engine.health_check()
        
        # Add model info if healthy
        model_info = None
        if health_result['status'] == 'healthy':
            model_info_data = inference_engine.get_model_info()
            if model_info_data and 'error' not in model_info_data:
                model_info = ModelInfoResponse(**model_info_data)
        
        # Add service stats
        service_stats = prediction_service.get_service_stats()
        cache_stats = cache_service.get_cache_stats()
        
        response = HealthCheckResponse(**health_result)
        response.model_info = model_info
        
        # Add additional details
        if not hasattr(response, 'details'):
            response.details = {}
        
        response.details = {
            'service_stats': service_stats,
            'cache_stats': cache_stats
        }
        
        return response
        
    except Exception as e:
        logger.error(f"Detailed health check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Service unhealthy: {str(e)}"
        )

@router.get(
    "/model",
    response_model=ModelInfoResponse,
    summary="Model information",
    description="Get detailed model information and metrics"
)
async def get_model_info():
    """Get model information and performance metrics"""
    try:
        model_info = inference_engine.get_model_info()
        
        if 'error' in model_info:
            raise HTTPException(
                status_code=503,
                detail=f"Model not available: {model_info['error']}"
            )
        
        return ModelInfoResponse(**model_info)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get model information: {str(e)}"
        )

@router.get(
    "/ready",
    summary="Readiness check",
    description="Check if service is ready to accept requests"
)
async def readiness_check():
    """Kubernetes readiness probe"""
    try:
        if not inference_engine.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded"
            )
        
        # Quick prediction test
        test_result = inference_engine.predict_single("test", include_features=False)
        
        if 'error' in test_result:
            raise HTTPException(
                status_code=503,
                detail=f"Model prediction failed: {test_result['error']}"
            )
        
        return {"status": "ready"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"Service not ready: {str(e)}"
        )

@router.get(
    "/live",
    summary="Liveness check",
    description="Check if service is alive"
)
async def liveness_check():
    """Kubernetes liveness probe"""
    return {"status": "alive"}