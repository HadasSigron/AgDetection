#!/usr/bin/env python3
"""Start AgVision FastAPI Server."""

import sys
import os
import argparse
from pathlib import Path

# Add project to Python path first
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
# Add agvision to path for internal imports
sys.path.insert(0, str(project_root / "agvision"))

from agvision.core.logging_config import get_logger
logger = get_logger("server_startup")

def main():
    """Server startup."""
    
    parser = argparse.ArgumentParser(description="Start AgVision Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    logger.info("🚀 Starting AgVision FastAPI Server...")
    logger.info(f"📍 URL: http://{args.host}:{args.port}")
    logger.info(f"📚 API Docs: http://{args.host}:{args.port}/docs")
    
    try:
        import uvicorn
        
        # Import string needed for reload mode
        app_import = "agvision.server.app:app"
        
        uvicorn.run(
            app_import,
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level="info"
        )
        
    except ImportError as e:
        logger.error(f"❌ Missing dependencies: {e}")
        logger.error("💡 Install: pip install -r requirements.txt")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\n👋 Server stopped by user")
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
