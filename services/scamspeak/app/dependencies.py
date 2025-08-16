"""
FastAPI dependencies for ScamSpeak service
"""
import time
from typing import Optional
from fastapi import HTTPException, Header, Request
from collections import defaultdict, deque
import logging

from .config import settings

logger = logging.getLogger(__name__)

# Simple in-memory rate limiter
class RateLimiter:
    """Simple rate limiter for API requests"""
    
    def __init__(self):
        self.requests = defaultdict(deque)
        self.window_size = 60  # 1 minute window
    
    async def check_rate_limit(self, api_key: str, count: int = 1):
        """Check if request is within rate limit"""
        current_time = time.time()
        user_requests = self.requests[api_key]
        
        # Remove old requests outside the window
        while user_requests and current_time - user_requests[0] > self.window_size:
            user_requests.popleft()
        
        # Check if adding new requests would exceed limit
        if len(user_requests) + count > settings.rate_limit_per_minute:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Maximum {settings.rate_limit_per_minute} requests per minute."
            )
        
        # Add new requests
        for _ in range(count):
            user_requests.append(current_time)

# Global rate limiter instance
rate_limiter = RateLimiter()

async def get_api_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None)
) -> str:
    """Extract and validate API key"""
    
    # For development, allow requests without API key
    if settings.debug:
        return "debug-key"
    
    # Check X-API-Key header
    if x_api_key:
        return x_api_key
    
    # Check Authorization header
    if authorization and authorization.startswith("Bearer "):
        return authorization[7:]  # Remove "Bearer " prefix
    
    # If no API key provided, use a default identifier
    return "anonymous"

async def log_request(request: Request):
    """Log incoming requests"""
    start_time = time.time()
    
    # Log request details
    logger.info(
        f"Request: {request.method} {request.url.path} "
        f"from {request.client.host if request.client else 'unknown'}"
    )
    
    return start_time

async def get_request_id(request: Request) -> str:
    """Generate unique request ID"""
    return f"{int(time.time())}-{id(request)}"

# Startup event handler
async def startup_event():
    """Initialize service on startup"""
    logger.info("Starting ScamSpeak service...")
    
    try:
        # Load model
        from .models.inference import inference_engine
        inference_engine.load_model()
        
        logger.info("ScamSpeak service started successfully")
        
    except Exception as e:
        logger.error(f"Failed to start ScamSpeak service: {e}")
        raise

# Shutdown event handler  
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down ScamSpeak service...")
    
    try:
        # Cleanup cache connections
        from .services.cache_service import cache_service
        if cache_service.redis_client:
            cache_service.redis_client.close()
        
        logger.info("ScamSpeak service shutdown complete")
        
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")