# P&ID Vision Trainer

A full-stack local application for training vision models on Piping and Instrumentation Diagram (P&ID) documents. The system leverages NVIDIA GPU for real-time telemetry monitoring and local PyTorch training.

## Features

- **Real-Time GPU Telemetry**: Monitor GPU utilization, memory, temperature, and power usage via WebSocket
- **Document Processing**: Upload PDFs or images, automatically label them using Google Gemini API
- **Local Training**: Fine-tune LayoutLMv3 model on your local GPU using the labeled dataset

## Architecture

- **Backend**: FastAPI (Python) with WebSocket support
- **Frontend**: React + TypeScript + Vite
- **ML Engine**: PyTorch + HuggingFace Transformers (LayoutLMv3)
- **GPU Monitoring**: pynvml (NVIDIA Management Library)

## Prerequisites

- NVIDIA GPU with CUDA support (tested on RTX 3080)
- Python 3.8+
- Node.js 18+ and npm
- NVIDIA drivers installed
- Google Gemini API key (for document auto-labeling)

## Setup

### Backend Setup

1. Navigate to the backend directory:
```bash
cd backend
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file from `.env.example`:
```bash
cp .env.example .env
```

5. Edit `.env` and add your Gemini API key and model name:
```
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

**Note**: `GEMINI_MODEL` is optional and defaults to `gemini-2.5-flash` if not specified. You can use `python list_gemini_models.py` to see available models.

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. (Optional) Create `.env` file to configure API URL:
```
VITE_API_URL=http://localhost:8000
```

## Running the Application

### Start Backend

**Important**: You must run the backend server from the `backend` directory.

```bash
cd backend
python -m uvicorn app.main:app --reload
```

The backend will start on `http://localhost:8000`

**Note**: If you're in the root directory, you'll get a `ModuleNotFoundError: No module named 'app'` error. Always run uvicorn from the `backend/` directory.

### Start Frontend

```bash
cd frontend
npm run dev
```

The frontend will start on `http://localhost:5173`

## Usage

1. **GPU Monitoring**: The GPU Status section automatically connects and displays real-time GPU metrics.

2. **Document Upload**:
   - Upload a PDF or image file using the Document Upload section
   - The system will send it to Gemini API for auto-labeling
   - Labels are saved locally in COCO format

3. **Training**:
   - Configure training hyperparameters (learning rate, batch size, epochs, warmup steps)
   - Click "Start Training" to begin fine-tuning LayoutLMv3
   - Monitor training progress in real-time via WebSocket
   - Training metrics (loss, epoch, step) are displayed in real-time

## GPU Telemetry Data

The GPU monitoring system provides the following real-time metrics:

### GPU Information
- **GPU ID**: Device index (typically 0 for single GPU systems)
- **GPU Name**: Device model name (e.g., "NVIDIA GeForce RTX 3080")

### Performance Metrics
- **GPU Utilization**: Current GPU usage percentage (0-100%)
  - Indicates how busy the GPU compute units are
  - Useful for monitoring training workload intensity

### Memory Metrics
- **Memory Used**: Currently allocated VRAM in megabytes
- **Memory Total**: Total available VRAM in megabytes
- **Memory Free**: Available VRAM in megabytes
- **Memory Usage Percentage**: Calculated utilization of VRAM
  - Critical for monitoring during training sessions
  - Helps identify memory bottlenecks

### Thermal Metrics
- **Temperature**: Current GPU temperature in Celsius
  - Monitored to prevent thermal throttling
  - Typical operating range: 40-85°C (varies by model)

### Power Metrics
- **Power Draw**: Current power consumption in Watts
- **Power Limit**: Maximum power limit in Watts (if available)
- **Power Usage Percentage**: Power draw relative to limit
  - Useful for monitoring power efficiency
  - Helps identify power-constrained workloads

### Data Updates
- Metrics are updated in real-time every **750ms** (0.75 seconds)
- Data is streamed via WebSocket for low-latency updates
- All metrics are displayed with appropriate units and formatting

## Project Structure

```
P&ID_Vision/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── routes/              # API endpoints
│   │   ├── services/            # Business logic
│   │   └── models/              # Pydantic schemas
│   ├── training/
│   │   └── layoutlmv3_trainer.py # Training script
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/          # React components
│   │   ├── hooks/               # Custom hooks
│   │   └── App.tsx
│   └── package.json
└── app_data/                     # Local data storage
    ├── uploads/                  # Raw PDFs
    ├── dataset/
    │   ├── images/               # Converted images
    │   └── labels/               # COCO format labels
    └── models/                   # Saved model checkpoints
```

## API Endpoints

- `GET /ws/telemetry` - WebSocket endpoint for GPU telemetry
- `POST /api/analyze` - Upload and analyze documents
- `POST /api/train/start` - Start training session
- `GET /api/train/status/{training_id}` - Get training status
- `POST /api/train/stop/{training_id}` - Stop training
- `WS /api/train/metrics/{training_id}` - WebSocket endpoint for training metrics

## Notes

- The Gemini API is used for initial labeling. You'll need a valid API key.
- Training requires at least one analyzed document in the dataset.
- GPU monitoring:
  - **Local monitoring**: Requires NVIDIA drivers and pynvml library (Linux/Windows with NVIDIA GPU)
  - **Remote monitoring**: Can monitor GPU on remote machines via SSH (nvidia-smi) or HTTP API
    - SSH method requires SSH access to the remote machine and nvidia-smi installed
    - HTTP method requires a GPU monitoring API endpoint on the remote machine
- The application stores all data locally in the `app_data/` directory.

### Remote GPU Monitoring Setup

To monitor a GPU on a remote machine:

**Option 1: SSH Method (Recommended)**
1. Ensure SSH access to the remote machine (password or key-based)
2. Ensure `nvidia-smi` is installed on the remote machine
3. Add to `.env`:
   ```
   REMOTE_GPU_HOST=192.168.1.100
   REMOTE_GPU_METHOD=ssh
   REMOTE_GPU_SSH_USER=your_username
   REMOTE_GPU_SSH_KEY=/path/to/ssh/key  # Optional
   REMOTE_GPU_ID=0  # Which GPU to monitor (default: 0)
   ```

**Option 2: HTTP API Method**
1. Copy `remote_gpu_server.py` to your remote GPU machine
2. Install dependencies on remote machine:
   ```bash
   pip install flask pynvml
   ```
3. Run the server on the remote machine:
   ```bash
   python remote_gpu_server.py --port 8001
   ```
4. Add to your main backend's `.env`:
   ```
   REMOTE_GPU_HOST=192.168.1.100
   REMOTE_GPU_METHOD=http
   REMOTE_GPU_HTTP_URL=http://192.168.1.100:8001/gpu/stats
   REMOTE_GPU_ID=0
   ```
   
   **Note**: The HTTP method requires running a separate server process on the remote machine, but doesn't need SSH keys.

## Troubleshooting

### Listing Available Gemini Models

If you encounter a 404 error for a Gemini model (e.g., "models/gemini-1.5-flash is not found"), you can list all available models:

```bash
cd backend
python list_gemini_models.py
```

This script will:
- Show all available models from your Gemini API
- Display which models support `generateContent` method
- Show model names you can use in your code

Make sure your `.env` file has `GEMINI_API_KEY` set before running this script.

## License

[Add your license here]
