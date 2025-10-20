"""Celery application configuration."""

from __future__ import annotations

import os
from celery import Celery
from kombu import Queue, Exchange


def create_celery_app() -> Celery:
    """Create and configure Celery application."""
    
    # Redis connection URL
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    
    # Create Celery app
    celery_app = Celery(
        "agvision_tasks",
        broker=redis_url,
        backend=redis_url,
        include=["agvision.core.queue.tasks"]
    )
    
    # Configure Celery
    celery_app.conf.update(
        # Task settings
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        
        # Worker settings  
        worker_prefetch_multiplier=1,  # Important for ML tasks
        task_acks_late=True,           # Acknowledge after completion
        worker_disable_rate_limits=True,
        
        # Task routing
        task_routes={
            "agvision.core.queue.tasks.run_classification": {"queue": "classification"},
            "agvision.core.queue.tasks.run_detection": {"queue": "detection"},
            "agvision.core.queue.tasks.run_segmentation": {"queue": "segmentation"},
        },
        
        # Queues definition
        task_queues=[
            Queue("classification", Exchange("classification"), routing_key="classification"),
            Queue("detection", Exchange("detection"), routing_key="detection"), 
            Queue("segmentation", Exchange("segmentation"), routing_key="segmentation"),
            Queue("default", Exchange("default"), routing_key="default"),
        ],
        
        # Result backend settings
        result_expires=3600,  # Results expire after 1 hour
        result_backend_transport_options={"master_name": "mymaster"},
        
        # Task execution settings
        task_soft_time_limit=1800,  # 30 minutes soft limit
        task_time_limit=2400,       # 40 minutes hard limit
        task_max_retries=3,
        task_default_retry_delay=60,
        
        # Monitoring
        worker_send_task_events=True,
        task_send_sent_event=True,
    )
    
    return celery_app


# Create the global Celery app instance
celery_app = create_celery_app()
