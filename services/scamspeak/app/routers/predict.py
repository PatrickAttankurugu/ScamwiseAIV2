"""
Prediction endpoints for ScamSpeak API
"""
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse
import logging

from ..schemas.requests import PredictionRequest, BatchPredictionRequest
from ..schemas.responses import PredictionResponse, BatchPredictionResponse, ErrorResponse
from ..services.prediction_service import prediction_service
from ..services.cache_service import cache_service
from ..dependencies import get_api_key, rate_limiter

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["predictions"])

@router.post(
    "/single",
    response_model=PredictionResponse,
    summary="Predict single text",
    description="Analyze a single text message for spam detection"
)
async def predict_single(
    request: PredictionRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(get_api_key)
):
    """Predict spam for single text message"""
    try:
        # Check cache first
        cached_result = await cache_service.get_prediction(
            text=request.text,
            include_features=request.include_features
        )
        
        if cached_result:
            logger.info("Returning cached prediction")
            return PredictionResponse(**cached_result)
        
        # Rate limiting
        await rate_limiter.check_rate_limit(api_key)
        
        # Get prediction
        result = await prediction_service.predict_single(request)
        
        # Cache result in background
        if cache_service.enabled:
            background_tasks.add_task(
                cache_service.set_prediction,
                request.text,
                result.dict(),
                request.include_features
            )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Single prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    summary="Predict batch of texts",
    description="Analyze multiple text messages for spam detection"
)
async def predict_batch(
    request: BatchPredictionRequest,
    api_key: str = Depends(get_api_key)
):
    """Predict spam for batch of text messages"""
    try:
        # Rate limiting (check for batch size)
        await rate_limiter.check_rate_limit(api_key, count=len(request.texts))
        
        # Get batch prediction
        result = await prediction_service.predict_batch(request)
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )

@router.get(
    "/stats",
    summary="Get prediction statistics",
    description="Get service statistics and performance metrics"
)
async def get_prediction_stats(api_key: str = Depends(get_api_key)):
    """Get prediction service statistics"""
    try:
        stats = prediction_service.get_service_stats()
        cache_stats = cache_service.get_cache_stats()
        
        return {
            "service_stats": stats,
            "cache_stats": cache_stats
        }
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get statistics: {str(e)}"
        )