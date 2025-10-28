"""Start Celery workers for local development."""

import os
import sys
import signal
import subprocess
from pathlib import Path
from typing import List
import time

# Add project to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "agvision"))

from agvision.core.logging_config import get_logger

logger = get_logger("workers_startup")


class WorkerManager:
    """Manage multiple Celery workers."""
    
    def __init__(self):
        self.processes: List[subprocess.Popen] = []
        
    def start_worker(self, queue: str, concurrency: int = 2) -> subprocess.Popen:
        """Start a Celery worker for specific queue."""
        
        cmd = [
            sys.executable, "-m", "celery", 
            "-A", "agvision.core.queue.celery_app",
            "worker",
            "--loglevel=info",
            f"--queues={queue}",
            f"--concurrency={concurrency}",
            f"--hostname={queue}@%h"
        ]
        
        logger.info(f"Starting {queue} worker with concurrency {concurrency}")
        logger.debug(f"Command: {' '.join(cmd)}")
        
        # Set environment
        env = os.environ.copy()
        env["REDIS_URL"] = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        self.processes.append(process)
        return process
        
    def start_flower(self) -> subprocess.Popen:
        """Start Flower monitoring interface."""
        
        cmd = [
            sys.executable, "-m", "celery",
            "-A", "agvision.core.queue.celery_app", 
            "flower",
            "--port=5555"
        ]
        
        logger.info("Starting Flower monitoring on http://localhost:5555")
        
        env = os.environ.copy()
        env["REDIS_URL"] = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        self.processes.append(process)
        return process
        
    def stop_all(self):
        """Stop all worker processes."""
        logger.info("Stopping all workers...")
        
        for process in self.processes:
            if process.poll() is None:  # Process is still running
                try:
                    process.terminate()
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.warning("Force killing process")
                    process.kill()
                    process.wait()
                    
        self.processes.clear()
        logger.info("All workers stopped")


def main():
    """Main entry point."""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Start AgVision Celery Workers")
    parser.add_argument("--classification", type=int, default=2, help="Classification workers concurrency")
    parser.add_argument("--detection", type=int, default=2, help="Detection workers concurrency") 
    parser.add_argument("--segmentation", type=int, default=1, help="Segmentation workers concurrency")
    parser.add_argument("--flower", action="store_true", help="Start Flower monitoring")
    parser.add_argument("--redis-check", action="store_true", default=True, help="Check Redis connection")
    
    args = parser.parse_args()
    
    # Check Redis connection
    if args.redis_check:
        try:
            import redis
            redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            client = redis.Redis.from_url(redis_url)
            client.ping()
            logger.info(f"✅ Redis connection successful: {redis_url}")
        except Exception as e:
            logger.error(f"❌ Redis connection failed: {e}")
            logger.error("Make sure Redis is running: docker run -d -p 6379:6379 redis:7-alpine")
            return 1
    
    manager = WorkerManager()
    
    def signal_handler(signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}")
        manager.stop_all()
        sys.exit(0)
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Start workers
        manager.start_worker("classification", args.classification)
        manager.start_worker("detection", args.detection)
        manager.start_worker("segmentation", args.segmentation)
        
        # Start Flower if requested
        if args.flower:
            manager.start_flower()
            
        logger.info("🚀 All workers started successfully!")
        logger.info("📊 Monitor at: http://localhost:5555 (if Flower enabled)")
        logger.info("🛑 Press Ctrl+C to stop all workers")
        
        # Wait for workers
        while True:
            time.sleep(1)
            
            # Check if any process died
            for i, process in enumerate(manager.processes):
                if process.poll() is not None:
                    logger.error(f"Worker process {i} died with code {process.returncode}")
                    # Could implement restart logic here
                    
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user")
        manager.stop_all()
        
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        manager.stop_all()
        return 1
        
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
