"""
ScamSpeak FastAPI Application
"""
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.utils import get_openapi
import time
import logging

from .config import settings
from .routers import predict, health
from .dependencies import startup_event, shutdown_event
from .schemas.responses import ErrorResponse

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="ScamSpeak API",
    description="SMS Spam Detection Service using BERT-based machine learning",
    version=settings.version,
    debug=settings.debug,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else settings.allowed_hosts,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Add trusted host middleware
if not settings.debug:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.allowed_hosts
    )

# Custom middleware for request logging and timing
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log requests and response times"""
    start_time = time.time()
    
    # Log request
    logger.info(
        f"Request: {request.method} {request.url.path} "
        f"from {request.client.host if request.client else 'unknown'}"
    )
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Add timing header
    response.headers["X-Process-Time"] = str(process_time)
    
    # Log response
    logger.info(
        f"Response: {response.status_code} "
        f"processed in {process_time*1000:.1f}ms"
    )
    
    return response

# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_type="HTTPException"
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            error_type="InternalServerError",
            details={"message": str(exc)} if settings.debug else None
        ).dict()
    )

# Include routers
app.include_router(predict.router)
app.include_router(health.router)

# Root endpoint
@app.get(
    "/",
    summary="Service Information",
    description="Get basic service information"
)
async def root():
    """Root endpoint with service information"""
    return {
        "service": "ScamSpeak",
        "version": settings.version,
        "description": "SMS Spam Detection Service",
        "status": "running",
        "docs": "/docs" if settings.debug else "disabled",
        "health": "/health",
        "predict": "/predict"
    }

# Service info endpoint
@app.get(
    "/info",
    summary="Detailed Service Information",
    description="Get detailed service information and configuration"
)
async def service_info():
    """Get detailed service information"""
    return {
        "service": {
            "name": settings.service_name,
            "version": settings.version,
            "debug": settings.debug
        },
        "model": {
            "name": settings.model_name,
            "path": settings.model_path,
            "max_sequence_length": settings.max_sequence_length,
            "device": settings.device
        },
        "performance": {
            "batch_size": settings.batch_size,
            "max_concurrent_requests": settings.max_concurrent_requests,
            "request_timeout": settings.request_timeout
        },
        "cache": {
            "enabled": settings.enable_cache,
            "ttl": settings.cache_ttl
        },
        "rate_limiting": {
            "per_minute": settings.rate_limit_per_minute,
            "burst": settings.rate_limit_burst
        }
    }

# Startup and shutdown events
app.add_event_handler("startup", startup_event)
app.add_event_handler("shutdown", shutdown_event)

# Custom OpenAPI schema
def custom_openapi():
    """Custom OpenAPI schema"""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title="ScamSpeak API",
        version=settings.version,
        description="""
        ## ScamSpeak - SMS Spam Detection Service
        
        A high-performance spam detection service using BERT-based machine learning.
        
        ### Features
        - **Real-time SMS spam detection** with >95% accuracy
        - **Batch processing** for multiple messages
        - **SMS-specific preprocessing** and feature extraction
        - **Caching** for improved performance
        - **Rate limiting** for API protection
        
        ### Authentication
        Include your API key in the `X-API-Key` header or `Authorization: Bearer <token>` header.
        
        ### Rate Limits
        - Maximum 1000 requests per minute per API key
        - Batch requests count as multiple requests
        
        ### Response Times
        - Single prediction: <100ms
        - Batch prediction: <50ms per message
        """,
        routes=app.routes,
    )
    
    # Add custom tags
    openapi_schema["tags"] = [
        {
            "name": "predictions",
            "description": "Spam detection predictions"
        },
        {
            "name": "health",
            "description": "Service health and monitoring"
        }
    ]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi