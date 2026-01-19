from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os
import signal
import sys
import asyncio
import logging
import logging.handlers
from contextlib import asynccontextmanager

# Load environment variables FIRST (before logging setup)
load_dotenv()


def setup_logging():
    """
    Centralized logging configuration for the entire application.
    Call this ONCE at startup before any other imports that use logging.
    """
    log_level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)

    log_format = os.getenv(
        "LOG_FORMAT",
        "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
    )
    date_format = "%Y-%m-%d %H:%M:%S"

    # Clear any existing handlers on root logger
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    root_logger.addHandler(console_handler)

    # Optional file handler with rotation
    log_file = os.getenv("LOG_FILE")
    if log_file:
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(log_format, date_format))
        root_logger.addHandler(file_handler)

    # Reduce noise from third-party libraries
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    return log_level


# Setup logging before any other imports
_log_level = setup_logging()
logger = logging.getLogger(__name__)
logger.info(f"Logging initialized at {logging.getLevelName(_log_level)} level")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown tasks.
    Handles graceful shutdown of the application.
    """
    # Startup
    logger.info("Starting P&ID Vision Trainer API...")
    
    # Create shutdown event and store in app state and shutdown module
    from app.shutdown import set_shutdown_event
    shutdown_event = asyncio.Event()
    app.state.shutdown_event = shutdown_event
    set_shutdown_event(shutdown_event)
    
    # Set up signal handlers for graceful shutdown (only works in main thread, on Unix)
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        shutdown_event.set()
    
    if sys.platform != 'win32':
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    yield
    
    # Shutdown
    logger.info("Shutting down gracefully...")
    shutdown_event.set()
    
    # Give a brief moment for WebSocket loops to detect shutdown and exit
    await asyncio.sleep(0.5)
    
    logger.info("Shutdown complete")


# Create FastAPI app with lifespan
app = FastAPI(
    title="P&ID Vision Trainer API",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Vite default port and common React port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from app.routes import telemetry, analyze, training

app.include_router(telemetry.router, tags=["telemetry"])
app.include_router(analyze.router, prefix="/api", tags=["analyze"])
app.include_router(training.router, prefix="/api/train", tags=["training"])


@app.get("/")
async def root():
    return {"message": "P&ID Vision Trainer API", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        timeout_graceful_shutdown=5,  # Give 5 seconds for graceful shutdown
    )
