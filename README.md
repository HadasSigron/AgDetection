# AgVision - Client-Server

Refactored PyQt monolithic application into a **minimal** client-server architecture.

## 🏗️ Architecture

- **FastAPI Server**: Exposes APIs for business logic and evaluation  
- **PyQt Client**: Same GUI, now calls server APIs instead of local execution
- **Core Engine**: Unchanged - reuses existing runners and datasets
- **Docker Support**: Simple containerized deployment

## ✨ Key Features

- **Same UI**: Identical PyQt interface - zero user impact
- **API Endpoints**: REST/JSON APIs replace local execution
- **Automatic Fallback**: Tries server first, falls back to local seamlessly  
- **Minimal Dependencies**: Only FastAPI + requests, no complex database
- **Easy Setup**: Works out-of-the-box with simple configuration

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone and build
git clone <repository>
cd AgDetection

# Start with docker-compose
docker-compose up --build

# Server will be available at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### Option 2: Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Start server
python start_server.py --reload

# In another terminal, start PyQt client
python -m agvision.ui.app
```

### Option 3: WSL Development

```bash
# In WSL
pip install -r requirements.txt
python start_server.py --host 0.0.0.0

# Access from Windows: http://localhost:8000
```

## 📚 API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/api/v1/health

### Key Endpoints

- `POST /api/v1/jobs/submit` - Submit evaluation job
- `GET /api/v1/jobs/{job_id}/status` - Check job status  
- `GET /api/v1/jobs/{job_id}/result` - Get results
- `POST /api/v1/models/upload` - Upload model
- `GET /api/v1/benchmarks` - List benchmarks
- `WS /api/v1/ws` - Real-time updates

## 🔧 Configuration

Copy `env_example.txt` to `.env` and customize:

```env
AGVISION_HOST=0.0.0.0
AGVISION_PORT=8000
AGVISION_MAX_CONCURRENT_JOBS=3
AGVISION_DATABASE_URL=sqlite:///storage/agvision.db
```

## 📁 Project Structure

```
AgDetection/
├── agvision/
│   ├── core/               # Shared evaluation engine
│   │   ├── runners/        # Task-specific runners
│   │   ├── datasets/       # Dataset adapters
│   │   ├── models/         # Model loaders
│   │   └── metrics/        # Evaluation metrics
│   ├── server/             # FastAPI server
│   │   ├── api/            # API endpoints  
│   │   ├── db/             # Database models
│   │   ├── background/     # Job processing
│   │   └── storage/        # File management
│   └── ui/                 # PyQt client
│       ├── screens/        # UI screens
│       ├── components/     # UI components
│       └── workers/        # Background workers
├── docker-compose.yml      # Container orchestration
├── Dockerfile              # Server container
└── start_server.py         # Development server
```

## 🔄 Migration from Monolithic

The system maintains **full backward compatibility**:

1. **Same Core Engine**: Uses existing runners and datasets
2. **Same GUI**: PyQt interface unchanged for users
3. **Same Configuration**: AppConfig and YAML benchmarks work as before
4. **API Layer**: New REST API exposes existing functionality

## 🐛 Troubleshooting

### Server Issues
```bash
# Check server health
curl http://localhost:8000/api/v1/health

# View logs
docker-compose logs agvision-server

# Reset database
rm storage/agvision.db && restart server
```

### Client Issues
```bash
# Test API connection
python -c "import requests; print(requests.get('http://localhost:8000/api/v1/health').json())"

# Check client logs in PyQt application
```

### Docker Issues
```bash
# Rebuild containers
docker-compose down && docker-compose up --build

# Clean volumes
docker-compose down -v
```

## 📈 Production Deployment

### Database Setup
```env
# Use PostgreSQL for production
AGVISION_DATABASE_URL=postgresql://user:pass@db:5432/agvision
```

### Scaling
```yaml
# docker-compose.prod.yml
services:
  agvision-server:
    deploy:
      replicas: 3
    environment:
      - AGVISION_WORKERS=4
```

### Security
- Change `AGVISION_SECRET_KEY`
- Configure CORS origins properly
- Use HTTPS with reverse proxy
- Secure database credentials

> All code docstrings are in English by project convention.
