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

- `POST /api/v1/evaluate` - Run evaluation and get results
- `POST /api/v1/models/upload` - Upload model file
- `GET /api/v1/models` - List uploaded models
- `GET /api/v1/results/{result_id}` - Get cached result by ID
- `GET /api/v1/results` - List recent results
- `GET /api/v1/health` - Health check

## 🔧 Configuration

### Environment Variables

The system uses simple environment-based configuration:

```env
# Server settings (optional)
AGVISION_SERVER_URL=http://localhost:8000

# Client evaluation mode (optional)
AGVISION_USE_API=auto  # auto/api/local
```

No complex database setup required - the server uses in-memory storage for simplicity.

## 📁 Project Structure

```
AgDetection/
├── agvision/
│   ├── core/               # Shared evaluation engine
│   │   ├── runners/        # Task-specific runners
│   │   ├── datasets/       # Dataset adapters
│   │   ├── models/         # Model loaders
│   │   ├── metrics/        # Evaluation metrics
│   │   └── config/         # Configuration management
│   ├── server/             # FastAPI server (minimal)
│   │   └── app.py          # Main server application
│   └── ui/                 # PyQt client
│       ├── api/            # Server API client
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
```

## 🚀 Deployment

### Docker Deployment
```bash
# Production deployment
docker-compose up -d
```

### Local Development
```bash
# Start server
python start_server.py --host 0.0.0.0 --port 8000

# Start client in another terminal
python -m agvision.ui.app
```

> All code docstrings are in English by project convention.
