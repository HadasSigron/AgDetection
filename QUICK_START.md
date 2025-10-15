# 🚀 AgVision Setup Guide

**Minimal client-server architecture - exactly as required by the specifications.**

## Prerequisites

- Python 3.10+
- pip

## 🔥 Option 1: Docker (Recommended)

```bash
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Start server with Docker
docker-compose up --build

# 3. Verify server: http://localhost:8000/docs

# 4. Run PyQt client
python -m agvision.ui.app
```

## 🏠 Option 2: Local Development

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start server
python start_server.py --reload

# 3. In another terminal, start client  
python -m agvision.ui.app
```

## 🔧 Option 3: WSL + Windows Client

```bash
# In WSL terminal:
pip install -r requirements.txt
python start_server.py --host 0.0.0.0

# In Windows:
# Set environment variable and run client
set AGVISION_SERVER_URL=http://localhost:8000
python -m agvision.ui.app
```

## ✅ Verify Installation

### 1. Test Server
```bash
# Check health
curl http://localhost:8000/api/v1/health

# Or run integration tests
python test_integration.py
```

### 2. Test Client
1. Open PyQt application
2. Click "⚙️ Evaluation Settings" button
3. Test server connection
4. Select evaluation mode (Auto/API/Local)

## 🎯 How to Use

### Method 1: Automatic Mode (Recommended)
1. **Default behavior**: Tries server first, falls back to local
2. **No configuration needed**
3. **Best for development**

### Method 2: Server Mode
1. Make sure server is running
2. In PyQt app: Settings → Server-based evaluation
3. Test connection
4. Run evaluations (they'll execute on server)

### Method 3: Local Mode  
1. In PyQt app: Settings → Local evaluation
2. Run evaluations (they'll execute locally, like before)

## 📱 UI Changes

The PyQt interface is **exactly the same** with one addition:
- **New button**: "⚙️ Evaluation Settings"
- **New indicator**: Shows which mode is active during runs

All existing functionality works as before!

## 🔄 Migration Notes

### What Changed:
- **Backend**: Now runs on FastAPI server
- **Communication**: UI talks to server via REST API
- **Evaluation**: Can run on server or locally

### What Stayed the Same:
- **UI Look & Feel**: Identical interface
- **Configuration**: Same YAML benchmarks
- **Results**: Same metrics and outputs
- **Workflow**: Same steps to run evaluations

## 🐛 Troubleshooting

### Server Won't Start
```bash
# Check if port 8000 is free
netstat -an | findstr :8000

# Try different port
python start_server.py --port 8001
```

### Client Can't Connect
```bash
# Test server manually
curl http://localhost:8000/api/v1/health

# Check firewall settings
# Set correct server URL in client
```

### Docker Issues
```bash
# Reset containers
docker-compose down && docker-compose up --build

# Check logs
docker-compose logs agvision-server
```

### Fallback to Local Mode
If server is not available, the client automatically falls back to local evaluation.
This ensures your workflow is never interrupted.

## 📈 Performance Benefits

### Server Mode:
- ✅ **Scalable**: Multiple clients can share one server
- ✅ **Resource sharing**: GPU/CPU resources managed centrally  
- ✅ **Background processing**: Jobs run even if client closes
- ✅ **Monitoring**: Real-time progress and logs

### Local Mode:
- ✅ **No dependencies**: Works offline
- ✅ **Immediate**: No network overhead
- ✅ **Private**: All data stays local

## 🔧 Configuration

### Environment Variables

```bash
# Evaluation mode
export AGVISION_USE_API=auto        # auto/api/local

# Server settings  
export AGVISION_SERVER_URL=http://localhost:8000
export AGVISION_MAX_CONCURRENT_JOBS=3

# File settings
export AGVISION_MAX_FILE_SIZE_MB=500
```

### Production Settings

```bash
# Use PostgreSQL
export AGVISION_DATABASE_URL=postgresql://user:pass@host/db

# Enable security
export AGVISION_SECRET_KEY=your-secure-key

# Restrict CORS
export AGVISION_CORS_ORIGINS=http://localhost:3000,https://yourdomain.com
```

## 🚢 Deployment

### Single Server
```bash
docker-compose up -d
```

### Scale Server
```yaml
# docker-compose.prod.yml
services:
  agvision-server:
    deploy:
      replicas: 3
```

### Load Balancer
```nginx
upstream agvision_backend {
    server localhost:8001;
    server localhost:8002;
    server localhost:8003;
}

server {
    location /api/ {
        proxy_pass http://agvision_backend;
    }
}
```

## 📞 Support

### Getting Help:
1. **Check logs**: Server logs show detailed error information
2. **Run tests**: `python test_integration.py`
3. **Health check**: Visit http://localhost:8000/api/v1/health
4. **API docs**: Visit http://localhost:8000/docs

### Common Issues:
- **Port conflicts**: Change server port in settings
- **Missing dependencies**: Run `pip install -r requirements.txt`
- **Network issues**: Check firewall and CORS settings
- **File permissions**: Ensure storage directory is writable

---

🎉 **That's it!** You now have a scalable client-server AgVision setup.

The system maintains full backward compatibility while adding powerful new server-based capabilities.
