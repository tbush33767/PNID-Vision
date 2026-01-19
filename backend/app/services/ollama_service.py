"""
Ollama Vision Service for local LLM inference.
Provides the same interface as GeminiService for easy swapping.
"""
import os
import json
import re
import logging
import time
import base64
import httpx
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Same prompt as Gemini for consistency
ANALYSIS_PROMPT = """Analyze this P&ID (Piping and Instrumentation Diagram) document image.
Identify all components such as:
- Pipes and lines
- Valves (control valves, gate valves, etc.)
- Instruments (pressure gauges, flow meters, etc.)
- Equipment (pumps, tanks, vessels, etc.)
- Text labels and annotations

Return the results as a JSON object with the following structure:
{
    "labels": [
        {
            "text": "component label text",
            "bbox": {"x": x_coordinate, "y": y_coordinate, "width": width, "height": height},
            "tag": "component_type"
        }
    ]
}

Coordinates should be normalized (0-1) relative to image dimensions.
Component types should be: pipe, valve, instrument, equipment, text, or other.

IMPORTANT: Return ONLY valid JSON, no markdown code blocks, no explanations.
"""


class OllamaService:
    """Service for integrating with Ollama API for local vision model inference."""

    def __init__(self):
        logger.info("=" * 60)
        logger.info("Initializing OllamaService...")
        init_start = time.perf_counter()

        self.base_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "llama3.2-vision:11b")
        self.timeout = float(os.getenv("OLLAMA_TIMEOUT", "600"))  # 10 min default

        logger.info(f"  Ollama Host: {self.base_url}")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Timeout: {self.timeout}s")

        # Test connection
        try:
            self._check_connection()
            logger.info("  Connection: OK")
        except Exception as e:
            logger.warning(f"  Connection: FAILED - {e}")
            logger.warning("  Ollama may not be running or model not loaded")

        logger.info(f"OllamaService initialized in {time.perf_counter() - init_start:.3f}s")
        logger.info("=" * 60)

    def _check_connection(self):
        """Check if Ollama is reachable and model is available."""
        with httpx.Client(timeout=10) as client:
            # Check if Ollama is running
            response = client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()

            # Check if model is available
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]

            if not any(self.model_name in name for name in model_names):
                available = ", ".join(model_names) if model_names else "none"
                logger.warning(f"  Model '{self.model_name}' not found. Available: {available}")
                logger.warning(f"  Run: ollama pull {self.model_name}")

    def _repair_truncated_json(self, json_str: str) -> str:
        """Attempt to repair truncated JSON by closing open brackets/braces."""
        open_braces = json_str.count('{') - json_str.count('}')
        open_brackets = json_str.count('[') - json_str.count(']')

        if open_braces == 0 and open_brackets == 0:
            return json_str

        logger.warning(f"[JSON Repair] Detected truncated JSON: {open_braces} unclosed braces, {open_brackets} unclosed brackets")

        # Find the last complete object in the labels array
        last_complete = json_str.rfind('"tag":')
        if last_complete > 0:
            after_tag = json_str[last_complete:]
            tag_end = after_tag.find('}')
            if tag_end > 0:
                truncate_at = last_complete + tag_end + 1
                json_str = json_str[:truncate_at]
                logger.info(f"[JSON Repair] Truncated to last complete label at char {truncate_at}")

        repaired = json_str.rstrip().rstrip(',')

        # Recount after truncation
        open_braces = repaired.count('{') - repaired.count('}')
        open_brackets = repaired.count('[') - repaired.count(']')

        repaired += ']' * open_brackets
        repaired += '}' * open_braces

        logger.info(f"[JSON Repair] Added {open_brackets} brackets and {open_braces} braces")
        return repaired

    def _extract_partial_labels(self, json_str: str) -> Dict[str, Any]:
        """Extract individual label objects using regex as fallback."""
        logger.warning("[JSON Parse] Attempting partial label extraction")

        labels = []
        label_pattern = r'\{\s*"text"\s*:\s*(?:"[^"]*"|null)\s*,\s*"bbox"\s*:\s*\{[^}]+\}\s*,\s*"tag"\s*:\s*"[^"]+"\s*\}'

        for match in re.finditer(label_pattern, json_str):
            try:
                label = json.loads(match.group(0))
                labels.append(label)
            except json.JSONDecodeError:
                continue

        logger.info(f"[JSON Parse] Extracted {len(labels)} labels via regex")
        return {"labels": labels}

    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Extract and parse JSON from Ollama response."""
        parse_start = time.perf_counter()
        logger.debug(f"[JSON Parse] Response length: {len(response_text)} chars")

        # Try to find JSON in the response
        # Remove markdown code blocks if present
        json_str = response_text.strip()

        # Remove ```json ... ``` wrapper
        if json_str.startswith("```"):
            json_str = re.sub(r'^```(?:json)?\s*', '', json_str)
            json_str = re.sub(r'\s*```$', '', json_str)

        # Find JSON object
        json_match = re.search(r'\{.*', json_str, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
        else:
            raise ValueError("Could not extract JSON from Ollama response")

        # Try to parse
        try:
            result = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(f"[JSON Parse] Initial parse failed: {e}")
            repaired = self._repair_truncated_json(json_str)
            try:
                result = json.loads(repaired)
                logger.info("[JSON Parse] Successfully parsed repaired JSON")
            except json.JSONDecodeError:
                result = self._extract_partial_labels(json_str)

        label_count = len(result.get('labels', []))
        logger.debug(f"[JSON Parse] Completed in {time.perf_counter() - parse_start:.3f}s, found {label_count} labels")
        return result

    def analyze_image_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg", stream: Optional[bool] = None) -> Dict[str, Any]:
        """
        Analyze image using Ollama vision model.

        Args:
            image_bytes: Raw image bytes
            mime_type: MIME type of the image (used for logging only)
            stream: Enable streaming output. Defaults to OLLAMA_STREAM env var or True.
        """
        total_start = time.perf_counter()

        if stream is None:
            stream = os.getenv("OLLAMA_STREAM", "true").lower() in ("true", "1", "yes")

        logger.info("-" * 60)
        logger.info("[Ollama Analysis] Starting new analysis request")
        logger.info(f"  Image size: {len(image_bytes):,} bytes ({len(image_bytes)/1024:.1f} KB)")
        logger.info(f"  MIME type: {mime_type}")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Streaming: {stream}")
        logger.info(f"  Prompt length: {len(ANALYSIS_PROMPT)} chars")

        # Encode image as base64
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')

        try:
            api_start = time.perf_counter()

            if stream:
                response_text = self._stream_generate(image_b64, api_start)
            else:
                response_text = self._sync_generate(image_b64)

            api_elapsed = time.perf_counter() - api_start

            # Parse response
            logger.debug("[Ollama] Parsing response JSON...")
            result = self._parse_json_response(response_text)

            # Summary
            total_elapsed = time.perf_counter() - total_start
            label_count = len(result.get('labels', []))

            logger.info("-" * 60)
            logger.info("[Ollama Analysis] COMPLETE")
            logger.info(f"  Total time: {total_elapsed:.3f}s")
            logger.info(f"  API call time: {api_elapsed:.3f}s ({api_elapsed/total_elapsed*100:.1f}% of total)")
            logger.info(f"  Labels found: {label_count}")

            if label_count > 0:
                tag_counts = {}
                for label in result.get('labels', []):
                    tag = label.get('tag', 'unknown')
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1
                logger.info(f"  Label breakdown: {tag_counts}")

            logger.info("-" * 60)

            return result

        except Exception as e:
            total_elapsed = time.perf_counter() - total_start
            logger.error("-" * 60)
            logger.error(f"[Ollama Analysis] FAILED after {total_elapsed:.3f}s")
            logger.error(f"  Error type: {type(e).__name__}")
            logger.error(f"  Error message: {str(e)}")

            if "connection" in str(e).lower():
                logger.error(f"  Hint: Check if Ollama is running at {self.base_url}")
            elif "timeout" in str(e).lower():
                logger.error("  Hint: Image may be too large or model too slow. Increase OLLAMA_TIMEOUT")

            logger.error("-" * 60)
            raise

    def _stream_generate(self, image_b64: str, api_start: float) -> str:
        """Generate response with streaming."""
        logger.info("[Ollama Stream] Sending request, waiting for stream...")

        payload = {
            "model": self.model_name,
            "prompt": ANALYSIS_PROMPT,
            "images": [image_b64],
            "stream": True,
            "options": {
                "temperature": 0.1,  # Low temp for structured output
                "num_predict": 8192,  # Max tokens
            }
        }

        response_chunks = []
        chunk_count = 0
        first_token_time = None
        total_chars = 0

        with httpx.Client(timeout=self.timeout) as client:
            with client.stream("POST", f"{self.base_url}/api/generate", json=payload) as response:
                response.raise_for_status()

                for line in response.iter_lines():
                    if not line:
                        continue

                    try:
                        data = json.loads(line)
                        chunk_text = data.get("response", "")

                        if chunk_text:
                            chunk_count += 1
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                                ttft = first_token_time - api_start
                                logger.info(f"[Ollama Stream] First token received in {ttft:.3f}s")

                            response_chunks.append(chunk_text)
                            total_chars += len(chunk_text)

                            # Log chunk preview at debug level
                            if chunk_count <= 5 or chunk_count % 50 == 0:
                                preview = chunk_text.replace('\n', '\\n')[:80]
                                logger.debug(f"[Ollama Stream] Chunk {chunk_count}: {preview}...")

                        if data.get("done", False):
                            break

                    except json.JSONDecodeError:
                        continue

        api_elapsed = time.perf_counter() - api_start
        logger.info(f"[Ollama Stream] Complete: {chunk_count} chunks, {total_chars} chars in {api_elapsed:.3f}s")

        if first_token_time and api_elapsed > (first_token_time - api_start):
            gen_time = api_elapsed - (first_token_time - api_start)
            tokens_per_sec = total_chars / gen_time if gen_time > 0 else 0
            logger.info(f"[Ollama Stream] Generation speed: ~{tokens_per_sec:.0f} chars/sec")

        return "".join(response_chunks)

    def _sync_generate(self, image_b64: str) -> str:
        """Generate response without streaming."""
        logger.info("[Ollama] Sending request to API...")

        payload = {
            "model": self.model_name,
            "prompt": ANALYSIS_PROMPT,
            "images": [image_b64],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 8192,
            }
        }

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()

        return data.get("response", "")

    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """Analyze image from file path."""
        logger.debug(f"[Ollama] Loading image from: {image_path}")
        load_start = time.perf_counter()

        with open(image_path, 'rb') as f:
            image_bytes = f.read()

        logger.debug(f"[Ollama] File loaded in {time.perf_counter() - load_start:.3f}s")

        ext = os.path.splitext(image_path)[1].lower()
        mime_map = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.bmp': 'image/bmp'}
        mime_type = mime_map.get(ext, 'image/jpeg')

        return self.analyze_image_bytes(image_bytes, mime_type)


# Singleton instance
_ollama_service = None


def get_ollama_service() -> OllamaService:
    """Get or create singleton Ollama service instance."""
    global _ollama_service
    if _ollama_service is None:
        logger.info("Creating new OllamaService singleton instance")
        _ollama_service = OllamaService()
    else:
        logger.debug("Reusing existing OllamaService instance")
    return _ollama_service
