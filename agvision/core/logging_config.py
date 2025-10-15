# core/logging_config.py
from __future__ import annotations
from loguru import logger
from pathlib import Path
import sys
from datetime import datetime

class LoggingManager:
    """Central logging management with loguru for different AgVision components."""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._setup_loggers()
            LoggingManager._initialized = True
    
    def _setup_loggers(self):
        """Setup loggers with different file outputs for different components."""
        # Remove default logger
        logger.remove()
        
        # Base log directory
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # Add console logger with level filtering
        logger.add(
            sys.stderr,
            level="INFO",
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            colorize=True
        )
        
        # General application logs
        logger.add(
            log_dir / "app.log",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days",
            compression="zip"
        )
        
        # Model loading and registry logs
        logger.add(
            log_dir / "models.log",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            filter=lambda record: "models" in record["name"].lower() or "registry" in record["name"].lower(),
            rotation="5 MB",
            retention="30 days",
            compression="zip"
        )
        
        # Scripts and utilities logs
        logger.add(
            log_dir / "scripts.log",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            filter=lambda record: "scripts" in record["name"].lower(),
            rotation="2 MB",
            retention="14 days",
            compression="zip"
        )
        
        # Runners and evaluation logs
        logger.add(
            log_dir / "runners.log",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            filter=lambda record: "runner" in record["name"].lower() or "eval" in record["name"].lower(),
            rotation="10 MB",
            retention="30 days",
            compression="zip"
        )
        
        # Dataset processing logs
        logger.add(
            log_dir / "datasets.log",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            filter=lambda record: "dataset" in record["name"].lower(),
            rotation="5 MB",
            retention="30 days",
            compression="zip"
        )
        
        # Error-only log for critical issues
        logger.add(
            log_dir / "errors.log",
            level="ERROR",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="5 MB",
            retention="90 days",
            compression="zip"
        )

    @staticmethod
    def get_logger(name: str = None):
        """Get a logger instance with optional name context."""
        # Ensure logging is initialized
        LoggingManager()
        
        if name:
            return logger.bind(name=name)
        return logger

# Convenience function for easy importing
def get_logger(name: str = None):
    """Get a configured logger instance."""
    return LoggingManager.get_logger(name)

# Initialize logging on module import
_logging_manager = LoggingManager()
