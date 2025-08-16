"""
ScamSpeak Service Configuration
"""
import os
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # Service Configuration
    service_name: str = "scamspeak"
    version: str = "2.0.0"
    debug: bool = False
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8001
    workers: int = 1
    
    # Model Configuration
    model_path: str = "models/scamspeakv2"
    model_name: str = "scamspeakv2"
    max_sequence_length: int = 128
    batch_size: int = 32
    device: str = "auto"  # auto, cpu, cuda
    
    # Performance Configuration
    max_concurrent_requests: int = 100
    request_timeout: int = 30
    model_warmup: bool = True
    
    # Cache Configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    cache_ttl: int = 3600  # 1 hour
    enable_cache: bool = True
    
    # Monitoring Configuration
    enable_metrics: bool = True
    metrics_port: int = 9001
    log_level: str = "INFO"
    
    # Rate Limiting
    rate_limit_per_minute: int = 1000
    rate_limit_burst: int = 100
    
    # Security
    api_key_header: str = "X-API-Key"
    allowed_hosts: list = ["*"]
    
    class Config:
        env_file = ".env"
        env_prefix = "SCAMSPEAK_"

# Global settings instance
settings = Settings()