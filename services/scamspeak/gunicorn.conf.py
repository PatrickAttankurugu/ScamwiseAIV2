"""
Gunicorn configuration for ScamSpeak service
"""
import os

# Server socket
bind = f"0.0.0.0:{os.getenv('SCAMSPEAK_PORT', 8001)}"
backlog = 2048

# Worker processes
workers = int(os.getenv('SCAMSPEAK_WORKERS', 1))
worker_class = "uvicorn.workers.UvicornWorker"
worker_connections = 1000
max_requests = 1000
max_requests_jitter = 50
preload_app = True
timeout = 30
keepalive = 2

# Logging
accesslog = "-"
errorlog = "-"
loglevel = os.getenv('SCAMSPEAK_LOG_LEVEL', 'info').lower()
access_log_format = '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s "%(f)s" "%(a)s" %(D)s'

# Process naming
proc_name = 'scamspeak'

# Server mechanics
daemon = False
pidfile = '/tmp/scamspeak.pid'
user = None
group = None
tmp_upload_dir = None

# SSL (for production)
keyfile = None
certfile = None