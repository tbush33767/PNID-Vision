import os
import json
import re
import logging
import time
import sys
from typing import Dict, Any, Optional
from functools import wraps

try:
    import google.genai as genai
    from google.genai import types
    USE_NEW_API = True
except ImportError:
    import google.generativeai as genai
    USE_NEW_API = False

from PIL import Image
import io

logger = logging.getLogger(__name__)
# Log level is controlled centrally via LOG_LEVEL env var in main.py


def timed_operation(operation_name: str):
    """Decorator to log timing for any operation"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            logger.debug(f"[{operation_name}] Starting...")
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.info(f"[{operation_name}] Completed in {elapsed:.3f}s")
                return result
            except Exception as e:
                elapsed = time.perf_counter() - start
                logger.error(f"[{operation_name}] Failed after {elapsed:.3f}s: {e}")
                raise
        return wrapper
    return decorator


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
"""


class GeminiService:
    """Service for integrating with Google Gemini API for document auto-labeling"""
    
    def __init__(self):
        logger.info("=" * 60)
        logger.info("Initializing GeminiService...")
        init_start = time.perf_counter()
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set")
        
        # Mask API key for logging
        masked_key = f"{api_key[:8]}...{api_key[-4:]}" if len(api_key) > 12 else "***"
        logger.debug(f"  API Key: {masked_key}")
        
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        logger.info(f"  Model: {self.model_name}")
        
        self.use_new_api = USE_NEW_API
        logger.info(f"  API Version: {'google.genai (new)' if USE_NEW_API else 'google.generativeai (legacy)'}")
        
        if USE_NEW_API:
            logger.debug("  Creating genai.Client...")
            client_start = time.perf_counter()
            self.client = genai.Client(api_key=api_key)
            logger.debug(f"  Client created in {time.perf_counter() - client_start:.3f}s")
        else:
            logger.debug("  Configuring legacy API...")
            config_start = time.perf_counter()
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(self.model_name)
            logger.debug(f"  Legacy API configured in {time.perf_counter() - config_start:.3f}s")
        
        logger.info(f"GeminiService initialized in {time.perf_counter() - init_start:.3f}s")
        logger.info("=" * 60)
    
    def _repair_truncated_json(self, json_str: str) -> str:
        """
        Attempt to repair truncated JSON by closing open brackets/braces.
        This handles cases where Gemini hits output token limits.
        """
        # Count open brackets
        open_braces = json_str.count('{') - json_str.count('}')
        open_brackets = json_str.count('[') - json_str.count(']')

        if open_braces == 0 and open_brackets == 0:
            return json_str  # Already balanced

        logger.warning(f"[JSON Repair] Detected truncated JSON: {open_braces} unclosed braces, {open_brackets} unclosed brackets")

        # Find the last complete object in the labels array
        # Look for the last complete label entry
        last_complete = json_str.rfind('"tag":')
        if last_complete > 0:
            # Find the end of this tag value and its closing brace
            after_tag = json_str[last_complete:]
            tag_end = after_tag.find('}')
            if tag_end > 0:
                truncate_at = last_complete + tag_end + 1
                json_str = json_str[:truncate_at]
                logger.info(f"[JSON Repair] Truncated to last complete label at char {truncate_at}")

        # Close any remaining open structures
        repaired = json_str.rstrip().rstrip(',')

        # Recount after truncation
        open_braces = repaired.count('{') - repaired.count('}')
        open_brackets = repaired.count('[') - repaired.count(']')

        # Close brackets first, then braces
        repaired += ']' * open_brackets
        repaired += '}' * open_braces

        logger.info(f"[JSON Repair] Added {open_brackets} brackets and {open_braces} braces to close JSON")
        return repaired

    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Extract and parse JSON from Gemini response, with repair for truncated output"""
        parse_start = time.perf_counter()
        logger.debug(f"[JSON Parse] Response length: {len(response_text)} chars")

        # Log first 200 chars of response for debugging
        preview = response_text[:200].replace('\n', '\\n')
        logger.debug(f"[JSON Parse] Response preview: {preview}...")

        # Extract JSON from markdown code block or raw
        json_match = re.search(r'```(?:json)?\s*(\{.*)', response_text, re.DOTALL)
        if json_match:
            logger.debug("[JSON Parse] Found JSON in markdown code block")
            json_str = json_match.group(1)
            # Remove trailing ``` if present
            if '```' in json_str:
                json_str = json_str[:json_str.rfind('```')]
        else:
            json_match = re.search(r'\{.*', response_text, re.DOTALL)
            if json_match:
                logger.debug("[JSON Parse] Found raw JSON object")
                json_str = json_match.group(0)
            else:
                raise ValueError("Could not extract JSON from Gemini response")

        # Try to parse, repair if needed
        try:
            result = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(f"[JSON Parse] Initial parse failed: {e}")
            # Attempt repair
            repaired_json = self._repair_truncated_json(json_str)
            try:
                result = json.loads(repaired_json)
                logger.info("[JSON Parse] Successfully parsed repaired JSON")
            except json.JSONDecodeError as e2:
                logger.error(f"[JSON Parse] Repair failed: {e2}")
                # Last resort: try to extract whatever labels we can
                result = self._extract_partial_labels(json_str)

        label_count = len(result.get('labels', []))
        logger.debug(f"[JSON Parse] Completed in {time.perf_counter() - parse_start:.3f}s, found {label_count} labels")
        return result

    def _extract_partial_labels(self, json_str: str) -> Dict[str, Any]:
        """
        Last resort: extract individual label objects using regex.
        This handles severely malformed JSON.
        """
        logger.warning("[JSON Parse] Attempting partial label extraction as last resort")

        labels = []
        # Match individual label objects
        label_pattern = r'\{\s*"text"\s*:\s*(?:"[^"]*"|null)\s*,\s*"bbox"\s*:\s*\{[^}]+\}\s*,\s*"tag"\s*:\s*"[^"]+"\s*\}'

        for match in re.finditer(label_pattern, json_str):
            try:
                label = json.loads(match.group(0))
                labels.append(label)
            except json.JSONDecodeError:
                continue

        logger.info(f"[JSON Parse] Extracted {len(labels)} labels via regex fallback")
        return {"labels": labels}
    
    def _log_stream_chunk(self, chunk_text: str, chunk_num: int, first_token_time: Optional[float], api_start: float):
        """Log a streaming chunk with timing info."""
        if chunk_num == 1 and first_token_time:
            ttft = first_token_time - api_start
            logger.info(f"[Gemini Stream] First token received in {ttft:.3f}s")

        # Log chunk content (truncate if too long)
        preview = chunk_text.replace('\n', '\\n')
        if len(preview) > 100:
            preview = preview[:100] + "..."
        logger.debug(f"[Gemini Stream] Chunk {chunk_num}: {preview}")

    def analyze_image_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg", stream: Optional[bool] = None) -> Dict[str, Any]:
        """
        Analyze image directly from bytes with detailed logging.

        Args:
            image_bytes: Raw image bytes
            mime_type: MIME type of the image
            stream: Enable streaming output. Defaults to GEMINI_STREAM env var or True.
        """
        total_start = time.perf_counter()

        # Determine if streaming is enabled
        if stream is None:
            stream = os.getenv("GEMINI_STREAM", "true").lower() in ("true", "1", "yes")

        logger.info("-" * 60)
        logger.info("[Gemini Analysis] Starting new analysis request")
        logger.info(f"  Image size: {len(image_bytes):,} bytes ({len(image_bytes)/1024:.1f} KB)")
        logger.info(f"  MIME type: {mime_type}")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Streaming: {stream}")
        logger.info(f"  Prompt length: {len(ANALYSIS_PROMPT)} chars")

        try:
            if self.use_new_api:
                # === NEW API PATH ===
                logger.debug("[Gemini] Using new google.genai API")

                # Build request
                logger.debug("[Gemini] Building request content...")
                build_start = time.perf_counter()
                contents = [
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(ANALYSIS_PROMPT),
                            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        ]
                    )
                ]
                logger.debug(f"[Gemini] Request built in {time.perf_counter() - build_start:.3f}s")

                api_start = time.perf_counter()

                if stream:
                    # === STREAMING MODE ===
                    logger.info("[Gemini Stream] Sending request, waiting for stream...")

                    response_chunks = []
                    chunk_count = 0
                    first_token_time = None
                    total_chars = 0

                    response_stream = self.client.models.generate_content_stream(
                        model=self.model_name,
                        contents=contents
                    )

                    for chunk in response_stream:
                        chunk_count += 1
                        if first_token_time is None:
                            first_token_time = time.perf_counter()

                        chunk_text = ""
                        if hasattr(chunk, 'text') and chunk.text:
                            chunk_text = chunk.text
                        elif hasattr(chunk, 'candidates') and chunk.candidates:
                            for candidate in chunk.candidates:
                                if hasattr(candidate, 'content') and candidate.content:
                                    for part in candidate.content.parts:
                                        if hasattr(part, 'text') and part.text:
                                            chunk_text += part.text

                        if chunk_text:
                            response_chunks.append(chunk_text)
                            total_chars += len(chunk_text)
                            self._log_stream_chunk(chunk_text, chunk_count, first_token_time, api_start)

                    api_elapsed = time.perf_counter() - api_start
                    response_text = "".join(response_chunks)

                    logger.info(f"[Gemini Stream] Complete: {chunk_count} chunks, {total_chars} chars in {api_elapsed:.3f}s")
                    if first_token_time:
                        tokens_per_sec = total_chars / (api_elapsed - (first_token_time - api_start)) if api_elapsed > (first_token_time - api_start) else 0
                        logger.info(f"[Gemini Stream] Generation speed: ~{tokens_per_sec:.0f} chars/sec")
                else:
                    # === NON-STREAMING MODE ===
                    logger.info("[Gemini] Sending request to API...")

                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=contents
                    )

                    api_elapsed = time.perf_counter() - api_start
                    logger.info(f"[Gemini] API response received in {api_elapsed:.3f}s")

                    if hasattr(response, 'usage_metadata'):
                        meta = response.usage_metadata
                        logger.debug(f"[Gemini] Token usage - Input: {getattr(meta, 'prompt_token_count', 'N/A')}, Output: {getattr(meta, 'candidates_token_count', 'N/A')}")

                    response_text = response.text

            else:
                # === LEGACY API PATH ===
                logger.debug("[Gemini] Using legacy google.generativeai API")

                # Convert bytes to PIL Image
                logger.debug("[Gemini] Converting bytes to PIL Image...")
                pil_start = time.perf_counter()
                image = Image.open(io.BytesIO(image_bytes))
                logger.debug(f"[Gemini] PIL conversion in {time.perf_counter() - pil_start:.3f}s - Size: {image.size}, Mode: {image.mode}")

                api_start = time.perf_counter()

                if stream:
                    # === STREAMING MODE (LEGACY) ===
                    logger.info("[Gemini Stream] Sending request, waiting for stream...")

                    response_chunks = []
                    chunk_count = 0
                    first_token_time = None
                    total_chars = 0

                    response_stream = self.model.generate_content(
                        [ANALYSIS_PROMPT, image],
                        stream=True
                    )

                    for chunk in response_stream:
                        chunk_count += 1
                        if first_token_time is None:
                            first_token_time = time.perf_counter()

                        chunk_text = ""
                        if hasattr(chunk, 'text') and chunk.text:
                            chunk_text = chunk.text

                        if chunk_text:
                            response_chunks.append(chunk_text)
                            total_chars += len(chunk_text)
                            self._log_stream_chunk(chunk_text, chunk_count, first_token_time, api_start)

                    api_elapsed = time.perf_counter() - api_start
                    response_text = "".join(response_chunks)

                    logger.info(f"[Gemini Stream] Complete: {chunk_count} chunks, {total_chars} chars in {api_elapsed:.3f}s")
                else:
                    # === NON-STREAMING MODE (LEGACY) ===
                    logger.info("[Gemini] Sending request to API...")

                    response = self.model.generate_content([ANALYSIS_PROMPT, image])

                    api_elapsed = time.perf_counter() - api_start
                    logger.info(f"[Gemini] API response received in {api_elapsed:.3f}s")

                    if hasattr(response, 'usage_metadata'):
                        logger.debug(f"[Gemini] Usage metadata: {response.usage_metadata}")

                    response_text = response.text

            # Parse response
            logger.debug("[Gemini] Parsing response JSON...")
            result = self._parse_json_response(response_text)

            # Summary
            total_elapsed = time.perf_counter() - total_start
            label_count = len(result.get('labels', []))

            logger.info("-" * 60)
            logger.info("[Gemini Analysis] COMPLETE")
            logger.info(f"  Total time: {total_elapsed:.3f}s")
            logger.info(f"  API call time: {api_elapsed:.3f}s ({api_elapsed/total_elapsed*100:.1f}% of total)")
            logger.info(f"  Labels found: {label_count}")

            # Log label breakdown by type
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
            logger.error(f"[Gemini Analysis] FAILED after {total_elapsed:.3f}s")
            logger.error(f"  Error type: {type(e).__name__}")
            logger.error(f"  Error message: {str(e)}")

            # Log additional details for common errors
            if "quota" in str(e).lower():
                logger.error("  Hint: API quota may be exceeded")
            elif "timeout" in str(e).lower():
                logger.error("  Hint: Request timed out - image may be too large")
            elif "invalid" in str(e).lower():
                logger.error("  Hint: Check API key and model name")

            logger.error("-" * 60)
            raise
    
    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """Analyze image from file path"""
        logger.debug(f"[Gemini] Loading image from: {image_path}")
        load_start = time.perf_counter()
        
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        
        logger.debug(f"[Gemini] File loaded in {time.perf_counter() - load_start:.3f}s")
        
        ext = os.path.splitext(image_path)[1].lower()
        mime_map = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.bmp': 'image/bmp'}
        mime_type = mime_map.get(ext, 'image/jpeg')
        
        return self.analyze_image_bytes(image_bytes, mime_type)


# Singleton instance
_gemini_service = None

def get_gemini_service() -> GeminiService:
    """Get or create singleton Gemini service instance"""
    global _gemini_service
    if _gemini_service is None:
        logger.info("Creating new GeminiService singleton instance")
        _gemini_service = GeminiService()
    else:
        logger.debug("Reusing existing GeminiService instance")
    return _gemini_service