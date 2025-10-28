# AgVision Queue-Based Architecture Setup

## 🎯 Overview

This guide helps you set up the new Redis + Celery queue-based architecture for high-concurrency processing.

## 🚀 Quick Start

### Option 1: Docker (Recommended for Testing)

```bash
# Install dependencies
pip install -r requirements.txt

# Start entire stack with Docker
docker-compose up --build

# Services will be available at:
# - FastAPI Server: http://localhost:8000
# - Flower Monitor: http://localhost:5555
# - Redis: localhost:6379
```

### Option 2: Local Development

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Redis (separate terminal)
docker run -d -p 6379:6379 --name agvision-redis redis:7-alpine

# 3. Start Celery workers (separate terminal)
python start_workers.py --flower

# 4. Start FastAPI server (separate terminal) 
python start_server.py --reload

# 5. Test the system
curl http://localhost:8000/api/v1/health
```

## 📋 System Architecture

```
Client Request → FastAPI Server → Redis Queue → Celery Workers → Results
      ↓              ↓                              ↓
   Task ID     Status Updates               Heavy ML Processing
```

### Components:

1. **FastAPI Server** (Port 8000): API endpoints, task submission
2. **Redis** (Port 6379): Message broker and result storage
3. **Celery Workers**: Background processing (classification, detection, segmentation)
4. **Flower** (Port 5555): Web monitoring interface

## 🔧 Configuration

### Environment Variables

```bash
# Redis connection
export REDIS_URL="redis://localhost:6379/0"

# Optional: Celery settings
export CELERY_WORKER_CONCURRENCY=2
export CELERY_TASK_TIMEOUT=1800
```

## 📚 API Usage

### 1. Submit Async Task

```bash
curl -X POST "http://localhost:8000/api/v1/evaluate" \
  -H "Content-Type: application/json" \
  -d '{
    "config": {
      "task": {"type": "classification"},
      "dataset": {"type": "folder", "path": "/path/to/data"}
    },
    "client_id": "client_123",
    "use_queue": true
  }'
```

Response:
```json
{
  "task_id": "abc123def",
  "status": "PENDING",
  "message": "Task submitted to queue successfully",
  "client_id": "client_123",
  "estimated_time": 300
}
```

### 2. Check Task Status

```bash
curl "http://localhost:8000/api/v1/tasks/abc123def/status"
```

Response:
```json
{
  "task_id": "abc123def",
  "status": "PROGRESS",
  "progress": {
    "current": 2,
    "total": 4,
    "message": "Running evaluation..."
  },
  "client_id": "client_123"
}
```

### 3. Get Results

```bash
curl "http://localhost:8000/api/v1/tasks/abc123def/result"
```

Response:
```json
{
  "success": true,
  "metrics": {"accuracy": 0.95, "f1": 0.94},
  "artifacts": {"confusion_matrix": "/path/to/cm.png"},
  "client_id": "client_123",
  "task_type": "classification"
}
```

### 4. Cancel Task

```bash
curl -X DELETE "http://localhost:8000/api/v1/tasks/abc123def"
```

## 🔍 Monitoring

### Flower Web UI

Visit http://localhost:5555 to monitor:
- Active/scheduled tasks
- Worker status and performance
- Queue lengths
- Task history and results

### Health Check

```bash
curl http://localhost:8000/api/v1/health
```

Returns system status including:
- Redis connection status
- Number of active Celery workers
- Queue statistics

## ⚡ Performance Tuning

### Worker Concurrency

```bash
# Start workers with different concurrency
python start_workers.py --classification 4 --detection 2 --segmentation 1
```

### Queue Priorities

Tasks are routed to specialized queues:
- `classification`: Fast, CPU-intensive
- `detection`: GPU-intensive, medium duration
- `segmentation`: Memory-intensive, longer duration

### Docker Scaling

```bash
# Scale workers horizontally
docker-compose up --scale celery-worker-classification=3
docker-compose up --scale celery-worker-detection=2
```

## 🐛 Troubleshooting

### Redis Connection Issues

```bash
# Check Redis is running
docker ps | grep redis

# Test connection
redis-cli ping

# Check logs
docker logs agvision-redis
```

### Worker Issues

```bash
# Check worker logs
docker logs agvision-worker-classification

# List active workers
celery -A agvision.core.queue.celery_app inspect active

# Restart workers
docker-compose restart celery-worker-classification
```

### Task Failures

```bash
# Check failed tasks
curl "http://localhost:8000/api/v1/tasks/TASK_ID/status"

# View in Flower
# http://localhost:5555/tasks
```

## 📊 Load Testing

### Basic Load Test

```bash
# Install artillery
npm install -g artillery

# Create test config
cat > load_test.yml << EOF
config:
  target: 'http://localhost:8000'
  phases:
    - duration: 60
      arrivalRate: 10
scenarios:
  - name: "Submit tasks"
    requests:
      - post:
          url: "/api/v1/evaluate"
          json:
            config:
              task:
                type: "classification"
              dataset:
                type: "folder"
                path: "/test/data"
            client_id: "load_test_{{ \$randomNumber() }}"
            use_queue: true
EOF

# Run test
artillery run load_test.yml
```

### Expected Performance

- **Sync Mode**: ~10 requests/second (limited by processing time)
- **Queue Mode**: ~100+ requests/second (limited by network/Redis)
- **Worker Throughput**: Depends on task complexity and hardware

## 🔄 Migration from Sync to Async

### Client Code Changes

```python
# Old sync code
response = requests.post("/api/v1/evaluate", json={"config": config})
result = response.json()

# New async code  
response = requests.post("/api/v1/evaluate", json={
    "config": config,
    "use_queue": True,
    "client_id": "my_client"
})
task_info = response.json()

# Poll for completion
task_id = task_info["task_id"]
while True:
    status = requests.get(f"/api/v1/tasks/{task_id}/status").json()
    if status["status"] in ["SUCCESS", "FAILURE"]:
        break
    time.sleep(5)

# Get results
result = requests.get(f"/api/v1/tasks/{task_id}/result").json()
```

### Backward Compatibility

Set `use_queue: false` in requests to use original sync processing:

```json
{
  "config": {...},
  "use_queue": false
}
```

---

## 🎉 Next Steps

1. **Load Balancing**: Add NGINX/Traefik for multiple server instances
2. **Database**: Persistent task storage with PostgreSQL
3. **Monitoring**: Prometheus + Grafana dashboards
4. **Auto-scaling**: Kubernetes deployment with HPA

For questions or issues, check the logs and monitoring interfaces!
