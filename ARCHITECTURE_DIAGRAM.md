# 🏗️ AgVision Architecture Diagram

## System Overview

```mermaid
graph TB
    subgraph "Client Layer"
        UI[PyQt Desktop Client<br/>🖥️ Screens & Components]
        UI_API[UI Background Workers<br/>⚡ Async Processing]
    end
    
    subgraph "API Layer (Middleware)"
        CLIENT[AgVision API Client<br/>🔄 HTTP Communication]
        AUTO[Auto-Detection<br/>🎯 Server Discovery]
    end
    
    subgraph "Server Layer"
        FASTAPI[FastAPI Server<br/>🚀 REST API Endpoints]
        CORS[CORS Middleware<br/>🌐 Cross-Origin Support]
        HEALTH[Health Check<br/>💚 System Status]
    end
    
    subgraph "Queue Layer (Middleware)"
        REDIS[(Redis<br/>📮 Message Broker)]
        CELERY_MASTER[Celery App<br/>🎛️ Task Orchestrator]
        
        subgraph "Specialized Workers"
            WORKER_CLS[Classification Worker<br/>🏷️ Image Classification]
            WORKER_DET[Detection Worker<br/>🎯 Object Detection]  
            WORKER_SEG[Segmentation Worker<br/>✂️ Image Segmentation]
        end
        
        FLOWER[Flower Monitor<br/>🌸 Web UI Dashboard]
    end
    
    subgraph "Core Engine Layer"
        subgraph "Runners"
            RUN_CLS[Classification Runner<br/>📊 Accuracy Metrics]
            RUN_DET[Detection Runner<br/>🎯 mAP Metrics]
            RUN_SEG[Segmentation Runner<br/>🖼️ IoU Metrics]
        end
        
        subgraph "Models"
            ONNX[ONNX Models<br/>⚡ Cross-platform]
            TORCH[PyTorch Models<br/>🔥 Native Support]
            YOLO[YOLO Models<br/>🚀 Real-time Detection]
        end
        
        subgraph "Datasets"
            COCO[COCO Format<br/>📋 JSON Annotations]
            VOC[Pascal VOC<br/>📄 XML Annotations]
            FOLDER[Image Folders<br/>📁 Classification]
        end
        
        METRICS[Metrics Engine<br/>📈 Performance Analysis]
        CONFIG[Configuration<br/>⚙️ YAML Settings]
    end
    
    subgraph "Data Layer"
        REGISTRY[(SQLite Registry<br/>🗃️ Model Database)]
        BENCHMARKS[(Benchmark Data<br/>📊 Test Datasets)]
        RESULTS[(Results Storage<br/>💾 Evaluation Outputs)]
        LOGS[(Log Files<br/>📝 System Logs)]
    end
    
    subgraph "Infrastructure"
        DOCKER[Docker Compose<br/>🐳 Container Orchestration]
        MONITORING[System Monitoring<br/>📊 Resource Usage]
    end

    %% Connections
    UI --> UI_API
    UI_API --> CLIENT
    CLIENT --> AUTO
    AUTO --> FASTAPI
    
    FASTAPI --> CORS
    FASTAPI --> HEALTH
    FASTAPI --> REDIS
    
    REDIS --> CELERY_MASTER
    CELERY_MASTER --> WORKER_CLS
    CELERY_MASTER --> WORKER_DET
    CELERY_MASTER --> WORKER_SEG
    
    WORKER_CLS --> RUN_CLS
    WORKER_DET --> RUN_DET
    WORKER_SEG --> RUN_SEG
    
    RUN_CLS --> ONNX
    RUN_CLS --> TORCH
    RUN_DET --> YOLO
    RUN_SEG --> ONNX
    
    RUN_CLS --> FOLDER
    RUN_DET --> COCO
    RUN_DET --> VOC
    RUN_SEG --> COCO
    
    RUN_CLS --> METRICS
    RUN_DET --> METRICS
    RUN_SEG --> METRICS
    
    METRICS --> CONFIG
    
    CELERY_MASTER --> FLOWER
    
    RUN_CLS --> REGISTRY
    RUN_DET --> REGISTRY
    RUN_SEG --> REGISTRY
    
    METRICS --> RESULTS
    FASTAPI --> LOGS
    CELERY_MASTER --> LOGS
    
    DOCKER -.-> FASTAPI
    DOCKER -.-> REDIS
    DOCKER -.-> WORKER_CLS
    DOCKER -.-> WORKER_DET
    DOCKER -.-> WORKER_SEG
    DOCKER -.-> FLOWER
    
    MONITORING -.-> DOCKER

    %% Styling
    classDef clientLayer fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef apiLayer fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef serverLayer fill:#e8f5e8,stroke:#2e7d32,stroke-width:2px
    classDef queueLayer fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    classDef coreLayer fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef dataLayer fill:#f1f8e9,stroke:#558b2f,stroke-width:2px
    classDef infraLayer fill:#eceff1,stroke:#455a64,stroke-width:2px
    
    class UI,UI_API clientLayer
    class CLIENT,AUTO apiLayer
    class FASTAPI,CORS,HEALTH serverLayer
    class REDIS,CELERY_MASTER,WORKER_CLS,WORKER_DET,WORKER_SEG,FLOWER queueLayer
    class RUN_CLS,RUN_DET,RUN_SEG,ONNX,TORCH,YOLO,COCO,VOC,FOLDER,METRICS,CONFIG coreLayer
    class REGISTRY,BENCHMARKS,RESULTS,LOGS dataLayer
    class DOCKER,MONITORING infraLayer
```

## Data Flow Diagram

```mermaid
sequenceDiagram
    participant Client as 🖥️ PyQt Client
    participant API as 🔄 API Client
    participant Server as 🚀 FastAPI Server
    participant Redis as 📮 Redis Queue
    participant Worker as ⚙️ Celery Worker
    participant Core as 🧠 Core Engine
    participant Storage as 💾 Data Storage

    Note over Client,Storage: 1. Evaluation Request Flow
    
    Client->>API: Submit Evaluation Request
    API->>API: Auto-detect Server
    API->>Server: POST /api/v1/evaluate
    
    alt Queue Mode
        Server->>Redis: Submit Task to Queue
        Redis->>Worker: Assign Task to Worker
        Worker->>Core: Execute ML Evaluation
        Core->>Storage: Store Results
        Worker->>Redis: Update Task Status
        Redis->>Server: Notify Completion
    else Direct Mode
        Server->>Core: Execute Directly
        Core->>Storage: Store Results
    end
    
    Server->>API: Return Results/Task ID
    API->>Client: Display Results

    Note over Client,Storage: 2. Monitoring Flow
    
    Client->>API: Check Task Status
    API->>Server: GET /api/v1/tasks/{id}/status
    Server->>Redis: Query Task Status
    Redis->>Server: Return Status
    Server->>API: Status Response
    API->>Client: Update Progress
```

## Component Interaction Matrix

| Layer | Client | API | Server | Queue | Core | Data |
|-------|--------|-----|--------|-------|------|------|
| **Client** | 🔄 UI Events | ➡️ HTTP Calls | - | - | - | - |
| **API** | ⬅️ Results | 🔄 Auto-detect | ➡️ REST API | - | - | - |
| **Server** | - | ⬅️ JSON Response | 🔄 FastAPI | ➡️ Task Submit | ⬅️ Direct Call | ➡️ Cache |
| **Queue** | - | - | ⬅️ Status Update | 🔄 Redis/Celery | ➡️ ML Tasks | - |
| **Core** | - | - | ⬅️ Results | ⬅️ Task Complete | 🔄 ML Pipeline | ➡️ Store Results |
| **Data** | - | - | ⬅️ Cached Data | - | ⬅️ Load Models | 🔄 Persistence |

## Deployment Modes

```mermaid
graph LR
    subgraph "Local Mode"
        L_CLIENT[Client] --> L_CORE[Core Engine]
        L_CORE --> L_DATA[Local Data]
    end
    
    subgraph "Server Mode"
        S_CLIENT[Client] --> S_API[API Client]
        S_API --> S_SERVER[FastAPI Server]
        S_SERVER --> S_QUEUE[Queue System]
        S_QUEUE --> S_CORE[Core Engine]
        S_CORE --> S_DATA[Shared Data]
    end
    
    subgraph "Auto Mode"
        A_CLIENT[Client] --> A_API[API Client]
        A_API --> A_DETECT{Server Available?}
        A_DETECT -->|Yes| A_SERVER[Use Server]
        A_DETECT -->|No| A_LOCAL[Use Local]
    end

    classDef mode fill:#f9f9f9,stroke:#333,stroke-width:2px
    class L_CLIENT,S_CLIENT,A_CLIENT mode
```

---

## 🎯 Key Features

- **🔄 Auto-Failover**: Automatic fallback from server to local mode
- **⚡ Async Processing**: Queue-based background processing
- **📊 Real-time Monitoring**: Flower dashboard for queue visualization
- **🐳 Containerized**: Docker Compose for easy deployment
- **🎯 Task-Specific Workers**: Specialized workers for each ML task
- **📈 Comprehensive Metrics**: Built-in evaluation metrics for all tasks
- **🔧 Flexible Configuration**: YAML-based configuration system

## 🚀 Quick Start Commands

```bash
# Start full system with Docker
docker-compose up --build

# Local development mode
python start_server.py --reload    # Terminal 1
python start_workers.py --flower   # Terminal 2
python -m agvision.ui.app          # Terminal 3

# Test system health
python test_queue_setup.py
```

## 📊 Monitoring URLs

- **FastAPI Server**: http://localhost:8000/docs
- **Flower Monitor**: http://localhost:5555
- **Health Check**: http://localhost:8000/api/v1/health
