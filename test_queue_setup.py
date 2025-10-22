"""Quick test script for Redis + Celery setup."""

import sys
import requests
import time
from pathlib import Path

# Add project to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "agvision"))


def test_redis_connection():
    """Test Redis connection."""
    try:
        import redis
        client = redis.Redis.from_url("redis://localhost:6379/0", decode_responses=True)
        client.ping()
        print("✅ Redis connection: OK")
    except ImportError as e:
        print(f"❌ Redis module not installed: {e}")
        assert False, f"Redis module missing: {e}. Install with: pip install redis"
    except Exception as e:
        print(f"❌ Redis connection failed: {e}")
        assert False, f"Redis connection failed: {e}. Make sure Redis is running."


def test_server_health():
    """Test FastAPI server health."""
    try:
        response = requests.get("http://localhost:8000/api/v1/health", timeout=5)
        response.raise_for_status()
        data = response.json()
        
        print(f"✅ Server health: OK")
        print(f"   - Redis connected: {data.get('redis_connected')}")
        print(f"   - Celery workers: {data.get('celery_workers')}")
        print(f"   - Queue stats: {data.get('queue_stats')}")
        
    except requests.exceptions.ConnectionError as e:
        print(f"❌ Server connection failed: {e}")
        assert False, "Server is not running. Start with: python start_server.py"
    except Exception as e:
        print(f"❌ Server health check failed: {e}")
        assert False, f"Server health check failed: {e}"


def test_async_evaluation():
    """Test async evaluation submission."""
    try:
        # Submit a test task
        test_config = {
            "task": {"type": "classification"},
            "dataset": {
                "type": "folder", 
                "path": "agvision/data/benchmarks/classification"
            }
        }
        
        request_data = {
            "config": test_config,
            "client_id": "test_client_123",
            "use_queue": True
        }
        
        response = requests.post(
            "http://localhost:8000/api/v1/evaluate",
            json=request_data,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            task_id = data.get("task_id")
            
            if task_id:
                print(f"✅ Task submission: OK (task_id: {task_id})")
                
                # Check task status
                status_response = requests.get(
                    f"http://localhost:8000/api/v1/tasks/{task_id}/status"
                )
                
                if status_response.status_code == 200:
                    status_data = status_response.json()
                    print(f"✅ Task status check: OK (status: {status_data.get('status')})")
                else:
                    assert False, f"Task status check failed: {status_response.status_code}"
                    
            else:
                assert False, "No task_id in response"
        else:
            assert False, f"Task submission failed: {response.status_code} - {response.text}"
            
    except requests.exceptions.ConnectionError as e:
        print(f"❌ Async evaluation test failed: {e}")
        assert False, "Server is not running. Start with: python start_server.py"
    except Exception as e:
        print(f"❌ Async evaluation test failed: {e}")
        assert False, f"Async evaluation failed: {e}"


def test_sync_evaluation():
    """Test sync evaluation (fallback mode)."""
    try:
        test_config = {
            "task": {"type": "classification"},
            "dataset": {
                "type": "folder",
                "path": "agvision/data/benchmarks/classification" 
            }
        }
        
        request_data = {
            "config": test_config,
            "client_id": "test_client_sync",
            "use_queue": False  # Force sync mode
        }
        
        response = requests.post(
            "http://localhost:8000/api/v1/evaluate", 
            json=request_data,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            if data.get("success"):
                print("✅ Sync evaluation: OK")
            else:
                assert False, f"Sync evaluation failed: {data.get('error')}"
        else:
            assert False, f"Sync evaluation HTTP error: {response.status_code} - {response.text}"
            
    except requests.exceptions.ConnectionError as e:
        print(f"❌ Sync evaluation test failed: {e}")
        assert False, "Server is not running. Start with: python start_server.py"
    except Exception as e:
        print(f"❌ Sync evaluation test failed: {e}")
        assert False, f"Sync evaluation failed: {e}"


def main():
    """Run all tests."""
    print("🧪 Testing Redis + Celery Queue Setup")
    print("=" * 50)
    
    tests = [
        ("Redis Connection", test_redis_connection),
        ("Server Health", test_server_health),
        ("Async Evaluation", test_async_evaluation),
        ("Sync Fallback", test_sync_evaluation),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n📋 Testing {test_name}...")
        success = test_func()
        results.append((test_name, success))
        
    print("\n" + "=" * 50)
    print("📊 Test Results:")
    
    all_passed = True
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        emoji = "✅" if success else "❌"
        print(f"   {emoji} {test_name}: {status}")
        
        if not success:
            all_passed = False
    
    print(f"\n🎯 Overall Status: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    
    if not all_passed:
        print("\n💡 Troubleshooting Tips:")
        print("   1. Make sure Redis is running: docker run -d -p 6379:6379 redis:7-alpine")
        print("   2. Start Celery workers: python start_workers.py")
        print("   3. Start FastAPI server: python start_server.py")
        print("   4. Check logs for detailed error messages")
        
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)