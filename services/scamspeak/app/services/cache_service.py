"""
Cache Service for ScamSpeak
"""
import redis
import json
import hashlib
import logging
from typing import Optional, Dict, Any
from ..config import settings

logger = logging.getLogger(__name__)

class CacheService:
    """Redis-based caching service"""
    
    def __init__(self):
        self.redis_client = None
        self.enabled = settings.enable_cache
        self.ttl = settings.cache_ttl
        
        if self.enabled:
            self._connect()
    
    def _connect(self):
        """Connect to Redis"""
        try:
            self.redis_client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                password=settings.redis_password,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5
            )
            
            # Test connection
            self.redis_client.ping()
            logger.info("Connected to Redis cache")
            
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}. Caching disabled.")
            self.enabled = False
            self.redis_client = None
    
    def _generate_key(self, text: str, include_features: bool = True) -> str:
        """Generate cache key for text"""
        # Create a hash of the text and parameters
        key_data = f"{text}:{include_features}"
        key_hash = hashlib.md5(key_data.encode()).hexdigest()
        return f"scamspeak:prediction:{key_hash}"
    
    async def get_prediction(self, text: str, include_features: bool = True) -> Optional[Dict[str, Any]]:
        """Get cached prediction"""
        if not self.enabled or not self.redis_client:
            return None
        
        try:
            key = self._generate_key(text, include_features)
            cached_data = self.redis_client.get(key)
            
            if cached_data:
                logger.debug(f"Cache hit for key: {key}")
                return json.loads(cached_data)
            else:
                logger.debug(f"Cache miss for key: {key}")
                return None
                
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
            return None
    
    async def set_prediction(self, text: str, result: Dict[str, Any], include_features: bool = True):
        """Cache prediction result"""
        if not self.enabled or not self.redis_client:
            return
        
        try:
            key = self._generate_key(text, include_features)
            cached_data = json.dumps(result, default=str)
            
            self.redis_client.setex(key, self.ttl, cached_data)
            logger.debug(f"Cached result for key: {key}")
            
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")
    
    async def invalidate_cache(self, pattern: str = "scamspeak:*"):
        """Invalidate cache entries matching pattern"""
        if not self.enabled or not self.redis_client:
            return
        
        try:
            keys = self.redis_client.keys(pattern)
            if keys:
                self.redis_client.delete(*keys)
                logger.info(f"Invalidated {len(keys)} cache entries")
        except Exception as e:
            logger.warning(f"Cache invalidation failed: {e}")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        if not self.enabled or not self.redis_client:
            return {'enabled': False}
        
        try:
            info = self.redis_client.info()
            return {
                'enabled': True,
                'connected': True,
                'used_memory': info.get('used_memory_human', 'unknown'),
                'connected_clients': info.get('connected_clients', 0),
                'keyspace_hits': info.get('keyspace_hits', 0),
                'keyspace_misses': info.get('keyspace_misses', 0),
                'keys_count': self.redis_client.dbsize()
            }
        except Exception as e:
            logger.warning(f"Failed to get cache stats: {e}")
            return {'enabled': True, 'connected': False, 'error': str(e)}

# Global cache service
cache_service = CacheService()