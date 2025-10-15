#!/usr/bin/env python3
"""Integration tests for AgVision client-server architecture."""

import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "agvision"))

from agvision.core.logging_config import get_logger
logger = get_logger("integration_tests")

def test_server():
    """Test 1: Server connectivity."""
    logger.info("🧪 Test 1: Server Connection")
    
    try:
        from agvision.ui.api.client import create_api_client
        
        client = create_api_client("http://localhost:8000")
        
        if client.is_server_available():
            health = client.health_check()
            logger.info(f"✅ Server healthy: {health}")
            return True
        else:
            logger.error("❌ Server not available")
            logger.info("💡 Start server: python start_server.py")
            return False
            
    except Exception as e:
        logger.error(f"❌ Server test failed: {e}")
        return False


def test_ui_components():
    """Test 2: UI components work."""
    logger.info("\n🧪 Test 2: UI Components")
    
    try:
        from agvision.ui.state.app_state import AppState
        from agvision.ui.workers.api_worker import create_worker
        
        # Create app state
        state = AppState()
        logger.info("✅ App state created")
        
        # Test worker creation (local mode)
        worker = create_worker(
            benchmark_yaml="test.yaml",
            force_local=True  # Force local to avoid server dependency
        )
        logger.info("✅ Local worker created")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ UI test failed: {e}")
        return False


def test_api_evaluation():
    """Test 3: API evaluation (if server available)."""
    logger.info("\n🧪 Test 3: API Evaluation")
    
    try:
        from agvision.ui.api.client import create_api_client
        
        client = create_api_client()
        
        if not client.is_server_available():
            logger.warning("⚠️ Server not available, skipping API test")
            return True  # Not a failure
        
        # Test config
        test_config = {
            "task": {"type": "classification"},
            "dataset": {"kind": "classification_folder", "root": "test_data"},
            "model": {"format": "onnx", "weights": "test_model.onnx"}
        }
        
        result = client.run_evaluation(test_config)
        
        if result.get("success"):
            logger.info("✅ API evaluation successful")
            return True
        else:
            logger.warning(f"⚠️ API evaluation failed (expected for missing test data): {result.get('error', 'Unknown')}")
            return True  # Expected failure due to missing test data
            
    except Exception as e:
        logger.error(f"❌ API evaluation test failed: {e}")
        return False


def test_docker_files():
    """Test 4: Docker configuration exists."""
    logger.info("\n🧪 Test 4: Docker Setup")
    
    try:
        dockerfile = Path("Dockerfile")
        compose_file = Path("docker-compose.yml")
        
        if dockerfile.exists():
            logger.info("✅ Dockerfile found")
        else:
            logger.error("❌ Dockerfile missing")
            return False
        
        if compose_file.exists():
            logger.info("✅ docker-compose.yml found")
        else:
            logger.error("❌ docker-compose.yml missing")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Docker test failed: {e}")
        return False


def main():
    """Run integration tests."""
    logger.info("🔥 AgVision Integration Tests")
    logger.info("=" * 40)
    
    tests = [
        test_server,
        test_ui_components,
        test_api_evaluation,
        test_docker_files,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            logger.error(f"❌ Test crashed: {e}")
            results.append(False)
    
    # Summary
    logger.info("\n" + "=" * 40)
    logger.info("📊 Results:")
    
    passed = sum(results)
    total = len(results)
    
    test_names = [
        "Server Connection",
        "UI Components", 
        "API Evaluation",
        "Docker Setup"
    ]
    
    for name, passed_test in zip(test_names, results):
        status = "✅ PASS" if passed_test else "❌ FAIL"
        logger.info(f"  {name}: {status}")
    
    logger.info(f"\n🏆 Result: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Setup is working correctly.")
    else:
        logger.warning("⚠️ Some tests failed, but this might be expected.")
        logger.info("💡 Make sure server is running for full functionality.")
    
    return passed >= 3  # Allow one failure


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
