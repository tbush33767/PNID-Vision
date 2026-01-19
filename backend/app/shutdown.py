"""
Module for managing graceful shutdown events.
This avoids circular imports by being imported after app creation.
"""
import asyncio

# Global shutdown event - will be set by main.py during lifespan
_shutdown_event: asyncio.Event = None


def get_shutdown_event() -> asyncio.Event:
    """Get the global shutdown event"""
    global _shutdown_event
    if _shutdown_event is None:
        _shutdown_event = asyncio.Event()
    return _shutdown_event


def set_shutdown_event(event: asyncio.Event):
    """Set the global shutdown event"""
    global _shutdown_event
    _shutdown_event = event
