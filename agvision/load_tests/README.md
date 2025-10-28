# AgVision Load Testing

Load testing suite for AgVision's large-scale multi-client architecture.

## Prerequisites

Install Artillery.js:
```bash
npm install -g artillery
```

## Running Load Tests

### Basic Load Test (100-500 concurrent clients)
```bash
cd load_tests
artillery run load_test_config.yml
```

### High Load Test (500-1000 concurrent clients)
```bash
artillery run load_test_config.yml --config config.phases[2].arrivalRate=500
```

### Custom Test Scenarios

#### Quick Health Check Test
```bash
artillery quick --count 100 --num 10 http://localhost/health
```

#### Rate Limiting Test
```bash
artillery run rate_limit_test.yml
```

#### Long-Running Task Test  
```bash
artillery run long_task_test.yml
```

## Test Scenarios

### 1. Health Check Test
- Tests `/health` and `/api/v1/health` endpoints
- Should maintain <100ms response time under load
- Tests failover behavior

### 2. Task Submission Test
- Submits classification/detection/segmentation tasks
- Tests queue capacity and task routing
- Validates rate limiting per client tier

### 3. Concurrent Client Test
- Simulates 100-1000 concurrent clients
- Different client tiers (free, basic, premium, enterprise)
- Tests resource isolation and quotas

### 4. Stress Test
- Pushes system beyond normal limits
- Tests graceful degradation
- Validates error handling

## Monitoring During Tests

### Real-time Metrics
- **NGINX**: http://localhost:8080/nginx_status
- **Flower**: http://localhost/flower/
- **Server Health**: http://localhost/api/v1/health

### Key Metrics to Watch
- Response times (p95, p99)
- Error rates (4xx, 5xx)
- Queue depths
- Worker utilization
- Memory/CPU usage

## Expected Performance Targets

### Response Times
- Health checks: <100ms (p95)
- Task submission: <500ms (p95)  
- Task status: <200ms (p95)

### Throughput
- Health checks: >1000 req/sec
- Task submissions: >100 req/sec
- No data loss under load

### Reliability
- <1% error rate under normal load
- <5% error rate under stress
- Graceful degradation, no crashes

## Interpreting Results

### Good Results ✅
```
Summary report:
  Scenarios launched:  5000
  Scenarios completed: 4950
  Requests completed:  14850
  Mean response/sec:   49.17
  Response time p95:   245ms
  Response time p99:   398ms
  Codes:
    200: 14750
    429: 100    # Expected rate limiting
```

### Concerning Results ⚠️
```
Summary report:
  Scenarios launched:  5000
  Scenarios completed: 3200  # Too many failures
  Response time p95:   2000ms  # Too slow
  Codes:
    200: 9600
    500: 2400  # Server errors
    503: 2800  # Service unavailable
```

## Troubleshooting

### High Error Rates
1. Check server logs: `docker logs agvision-server-1`
2. Check worker status: `docker logs agvision-worker-classification`
3. Verify Redis: `docker logs agvision-redis`

### Slow Response Times  
1. Check CPU/memory usage
2. Scale workers: `docker-compose up --scale celery-worker-classification=6`
3. Tune NGINX: increase worker connections

### Rate Limiting Issues
1. Adjust client quotas in Redis
2. Review rate limiting configuration
3. Check client ID distribution

## Load Test Profiles

### Development Testing
```bash
# Light load for development
artillery run load_test_config.yml --config config.phases[2].arrivalRate=50
```

### Staging Testing  
```bash
# Production-like load
artillery run load_test_config.yml --config config.phases[2].arrivalRate=200
```

### Production Validation
```bash
# Full scale test
artillery run load_test_config.yml --config config.phases[2].arrivalRate=500
```
