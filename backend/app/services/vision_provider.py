"""
Vision Provider Factory - switches between Gemini and Ollama based on configuration.
"""
import os
import logging
from typing import Protocol, Dict, Any, Optional

logger = logging.getLogger(__name__)


class VisionProvider(Protocol):
    """Protocol defining the interface for vision providers."""

    def analyze_image_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg", stream: Optional[bool] = None) -> Dict[str, Any]:
        """Analyze an image and return detected labels."""
        ...

    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """Analyze an image from file path."""
        ...


# Singleton instance
_vision_provider: Optional[VisionProvider] = None


def get_vision_provider() -> VisionProvider:
    """
    Get the configured vision provider.

    Set VISION_PROVIDER env var to choose:
    - "gemini" (default): Use Google Gemini API
    - "ollama": Use local Ollama with vision model

    For Ollama, also set:
    - OLLAMA_HOST: Ollama server URL (default: http://localhost:11434)
    - OLLAMA_MODEL: Model name (default: llama3.2-vision:11b)
    """
    global _vision_provider

    if _vision_provider is not None:
        return _vision_provider

    provider_name = os.getenv("VISION_PROVIDER", "gemini").lower()

    logger.info(f"Initializing vision provider: {provider_name}")

    if provider_name == "ollama":
        from app.services.ollama_service import get_ollama_service
        _vision_provider = get_ollama_service()
        logger.info("Using Ollama for vision analysis")
    else:
        from app.services.gemini_service import get_gemini_service
        _vision_provider = get_gemini_service()
        logger.info("Using Gemini for vision analysis")

    return _vision_provider


def reset_vision_provider():
    """Reset the vision provider (useful for testing or config changes)."""
    global _vision_provider
    _vision_provider = None
    logger.info("Vision provider reset")
