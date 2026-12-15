
"""
Grid Station Protection & Control Fault Troubleshooting Assistant
PDF ingestion and schematic analysis using Groq Vision.

Features:
- Renders scanned PDF pages into images.
- Analyses schematic pages using a Groq vision model.
- Processes up to MAX_PAGES pages (default: 300).
- Saves each successfully analysed page immediately.
- Reuses cached page analyses when the same PDF is uploaded again.
- Handles malformed or incomplete JSON responses.
- Retries temporary API errors with exponential backoff.
"""

import os
import re
import json
import time
import random
import base64
import hashlib
import logging

from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Optional

import fitz
from PIL import Image
from groq import Groq
from dotenv import load_dotenv


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAX_PAGES = int(os.getenv("MAX_PAGES", "300"))

DEFAULT_DPI = int(os.getenv("PDF_DPI", "220"))
DEFAULT_MAX_IMAGE_EDGE = int(os.getenv("MAX_IMAGE_EDGE", "1800"))
DEFAULT_JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "82"))

DEFAULT_REQUEST_DELAY = float(os.getenv("GROQ_REQUEST_DELAY", "2.0"))
DEFAULT_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "6"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# VISION PROMPTS
# ---------------------------------------------------------

VISION_PROMPT = """
You are an experienced high-voltage substation protection and
control schematic-reading assistant.

Carefully inspect the supplied scanned engineering drawing.

Extract the information that is actually visible on the page.

Return ONLY valid JSON using this exact structure:

{
  "sheet_title": "visible title or Not legible",
  "drawing_number": "visible drawing number or Not legible",
  "bay_or_feeder": "visible bay or feeder name or Not specified",

  "device_codes": [
    "ANSI/IEC device codes exactly as visible, e.g. 21, 50/51, 67, 86, 87, 52a, 52b"
  ],

  "relay_models": [
    "exact visible relay model names"
  ],

  "terminal_blocks": [
    "exact terminal block identifiers and terminal numbers"
  ],

  "wire_tags": [
    "exact wire, ferrule and cable identifiers"
  ],

  "power_rails": [
    "exact DC/AC bus labels and polarity, e.g. +110V DC, -110V DC"
  ],

  "contact_states": [
    "NO/NC contact states and contact identifiers, only when visibly indicated"
  ],

  "circuits": [
    {
      "name": "sub-circuit name",
      "path": "describe the visible functional path in order, preserving exact labels",
      "components": [
        "visible component labels"
      ],
      "terminals": [
        "visible terminal references"
      ],
      "uncertainties": [
        "labels that are blurred, obscured or ambiguous"
      ]
    }
  ],

  "page_summary": "concise description of what this sheet visibly contains",

  "illegible_or_uncertain": [
    "specific unreadable labels or drawing areas"
  ]
}

IMPORTANT RULES:

1. Never invent a missing tag, terminal, device code, contact state,
   polarity, connection or relay model.

2. Do not claim electrical continuity merely because two lines
   appear to meet.

3. Describe only connections that are visually clear.

4. Distinguish between a label that is absent and one that is
   present but illegible.

5. Preserve punctuation, spaces and separators in wire and
   terminal identifiers.

6. If a drawing is too poor to read, explicitly state this.

7. Do not assume that a circuit is electrically healthy or faulty.

8. Do not provide operating instructions for electrical equipment.

9. Return JSON only. Do not include Markdown fences or explanations.
"""


COMPACT_VISION_PROMPT = """
Inspect this high-voltage substation protection and control schematic.

Extract only information clearly visible in the drawing.

Return ONLY valid JSON in this structure:

{
  "sheet_title": "title or Not legible",
  "drawing_number": "number or Not legible",
  "bay_or_feeder": "bay/feeder or Not specified",
  "device_codes": [],
  "relay_models": [],
  "terminal_blocks": [],
  "wire_tags": [],
  "power_rails": [],
  "contact_states": [],
  "circuits": [
    {
      "name": "",
      "path": "",
      "components": [],
      "terminals": [],
      "uncertainties": []
    }
  ],
  "page_summary": "",
  "illegible_or_uncertain": []
}

Rules:
- Copy identifiers exactly as visible.
- Do not invent missing information.
- Do not assume electrical connections.
- Report unreadable labels as uncertain.
- Keep the response concise.
- Return valid JSON only.
"""


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def calculate_sha256(data: bytes) -> str:
    """Calculate SHA-256 hash of uploaded PDF."""

    return hashlib.sha256(data).hexdigest()


def get_cache_folder(pdf_sha256: str) -> Path:
    """Return cache folder for a particular PDF."""

    folder = CACHE_DIR / pdf_sha256
    folder.mkdir(parents=True, exist_ok=True)

    return folder


def get_page_cache_folder(pdf_sha256: str) -> Path:
    """Return folder containing individual page cache files."""

    folder = get_cache_folder(pdf_sha256) / "page_index"
    folder.mkdir(parents=True, exist_ok=True)

    return folder


def safe_json_save(file_path: Path, data: dict) -> None:
    """Safely save JSON data to disk."""

    file_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = file_path.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_file.replace(file_path)


def safe_json_load(file_path: Path) -> Optional[dict]:
    """Load JSON cache safely."""

    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        logger.warning("Unable to read cache: %s", file_path)
        return None


# ---------------------------------------------------------
# PDF RENDERING
# ---------------------------------------------------------

def render_pdf(
    pdf_bytes: bytes,
    dpi: int = DEFAULT_DPI,
    max_pages: int = MAX_PAGES,
    output_dir: Optional[Path] = None
) -> list[dict[str, Any]]:
    """
    Render PDF pages into JPEG images.

    Only the first max_pages pages are rendered.

    Returns a list containing:
    - page_number
    - image_path
    """

    if output_dir is None:
        output_dir = CACHE_DIR / "temporary_render"

    output_dir.mkdir(parents=True, exist_ok=True)

    rendered_pages = []

    try:
        pdf_document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        total_pages = len(pdf_document)

        pages_to_render = min(total_pages, max_pages)

        zoom = dpi / 72.0

        matrix = fitz.Matrix(zoom, zoom)

        logger.info(
            "PDF contains %s pages. Rendering %s pages.",
            total_pages,
            pages_to_render
        )

        for page_index in range(pages_to_render):

            page = pdf_document.load_page(page_index)

            pixmap = page.get_pixmap(
                matrix=matrix,
                alpha=False
            )

            image = Image.frombytes(
                "RGB",
                [pixmap.width, pixmap.height],
                pixmap.samples
            )

            image_path = output_dir / (
                f"page_{page_index + 1:04d}.jpg"
            )

            image.save(
                image_path,
                format="JPEG",
                quality=DEFAULT_JPEG_QUALITY,
                optimize=True
            )

            rendered_pages.append({
                "page_number": page_index + 1,
                "image_path": str(image_path)
            })

        pdf_document.close()

        return rendered_pages

    except Exception as error:
        logger.exception("PDF rendering failed.")
        raise RuntimeError(
            f"Unable to render PDF: {error}"
        ) from error


# ---------------------------------------------------------
# IMAGE PREPARATION
# ---------------------------------------------------------

def prepare_image(
    image_path: str,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
) -> str:
    """
    Resize image if required and convert to base64 JPEG.

    Returns base64 encoded image.
    """

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        width, height = image.size

        longest_edge = max(width, height)

        if longest_edge > max_image_edge:

            scale = max_image_edge / longest_edge

            new_width = int(width * scale)
            new_height = int(height * scale)

            image = image.resize(
                (new_width, new_height),
                Image.Resampling.LANCZOS
            )

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=jpeg_quality,
            optimize=True
        )

        image_bytes = buffer.getvalue()

    return base64.b64encode(image_bytes).decode("utf-8")


# ---------------------------------------------------------
# JSON EXTRACTION
# ---------------------------------------------------------

def _remove_markdown_fences(text: str) -> str:
    """Remove Markdown code fences from model output."""

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    return text.strip()


def _extract_json(text: str) -> dict:
    """
    Extract the first valid JSON object from model output.

    Handles:
    - Markdown code fences.
    - Explanatory text before or after JSON.
    - Trailing commas.
    - JSON objects embedded in other text.

    Raises ValueError if no valid JSON object is found.
    """

    if not text or not text.strip():
        raise ValueError("Vision model returned an empty response.")

    cleaned = _remove_markdown_fences(text)

    decoder = json.JSONDecoder()

    # Find possible JSON object starting positions.
    start_positions = [
        match.start()
        for match in re.finditer(r"\{", cleaned)
    ]

    for start in start_positions:

        candidate = cleaned[start:]

        # First attempt: parse normally.
        try:
            parsed, _ = decoder.raw_decode(candidate)

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            pass

        # Second attempt: remove trailing commas.
        repaired = re.sub(
            r",\s*([}\]])",
            r"\1",
            candidate
        )

        try:
            parsed, _ = decoder.raw_decode(repaired)

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            pass

    excerpt = cleaned[:1200]

    raise ValueError(
        "Vision model did not return valid JSON. "
        f"Response excerpt:\n{excerpt}"
    )


# ---------------------------------------------------------
# GROQ API RETRY HANDLING
# ---------------------------------------------------------

def _chat_with_retry(
    client: Groq,
    messages: list,
    model: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base: float = 2.0,
    max_tokens: int = 6000
):
    """
    Send a Groq chat completion request.

    Retries temporary errors such as:
    - Rate limits (429)
    - Server errors (5xx)
    - Connection errors
    - Timeout errors
    """

    for attempt in range(max_retries + 1):

        try:

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens
            )

            return response

        except Exception as error:

            status_code = getattr(
                error,
                "status_code",
                None
            )

            error_text = str(error).lower()

            retryable = (
                status_code == 429
                or status_code == 408
                or (
                    status_code is not None
                    and status_code >= 500
                )
                or "timeout" in error_text
                or "connection" in error_text
                or "temporarily unavailable" in error_text
            )

            if not retryable or attempt >= max_retries:

                logger.exception(
                    "Groq API request failed permanently."
                )

                raise

            wait_time = (
                backoff_base ** attempt
            ) + random.uniform(0.5, 1.5)

            logger.warning(
                "Groq request failed. Retrying in %.1f seconds. "
                "Attempt %s/%s. Error: %s",
                wait_time,
                attempt + 1,
                max_retries,
                error
            )

            time.sleep(wait_time)

    raise RuntimeError("Groq API request failed after retries.")


# ---------------------------------------------------------
# GROQ VISION REQUEST
# ---------------------------------------------------------

def _send_vision_request(
    client: Groq,
    model: str,
    image_base64: str,
    prompt: str,
    max_tokens: int,
    max_retries: int,
    backoff_base: float
):
    """Send a single image analysis request to Groq."""

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/jpeg;base64,"
                            + image_base64
                        )
                    }
                }
            ]
        }
    ]

    response = _chat_with_retry(
        client=client,
        messages=messages,
        model=model,
        max_retries=max_retries,
        backoff_base=backoff_base,
        max_tokens=max_tokens
    )

    message = response.choices[0].message

    raw_response = message.content or ""

    finish_reason = response.choices[0].finish_reason

    return raw_response, finish_reason


# ---------------------------------------------------------
# NORMALIZE MODEL OUTPUT
# ---------------------------------------------------------

def _normalize_analysis(parsed: dict) -> dict:
    """
    Ensure all expected fields exist and have correct types.
    """

    list_fields = [
        "device_codes",
        "relay_models",
        "terminal_blocks",
        "wire_tags",
        "power_rails",
        "contact_states",
        "illegible_or_uncertain"
    ]

    for field in list_fields:

        value = parsed.get(field, [])

        if not isinstance(value, list):
            value = [str(value)] if value else []

        parsed[field] = value

    circuits = parsed.get("circuits", [])

    if not isinstance(circuits, list):
        circuits = []

    normalized_circuits = []

    for circuit in circuits:

        if not isinstance(circuit, dict):
            continue

        for field in [
            "components",
            "terminals",
            "uncertainties"
        ]:

            value = circuit.get(field, [])

            if not isinstance(value, list):
                value = [str(value)] if value else []

            circuit[field] = value

        circuit.setdefault("name", "")
        circuit.setdefault("path", "")

        normalized_circuits.append(circuit)

    parsed["circuits"] = normalized_circuits

    string_fields = [
        "sheet_title",
        "drawing_number",
        "bay_or_feeder",
        "page_summary"
    ]

    for field in string_fields:

        value = parsed.get(field, "")

        if not isinstance(value, str):
            value = str(value)

        parsed[field] = value

    return parsed


# ---------------------------------------------------------
# ANALYSE ONE PDF PAGE
# ---------------------------------------------------------

def _analyze_page(
    client: Groq,
    image_path: str,
    page_number: int,
    model: str,
    pdf_sha256: str,
    pdf_name: str,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base: float = 2.0
) -> dict[str, Any]:
    """
    Analyse one rendered schematic page.

    First attempts the detailed prompt.
    If JSON parsing fails, retries with a shorter prompt.
    """

    logger.info(
        "Analysing PDF page %s",
        page_number
    )

    image_base64 = prepare_image(
        image_path=image_path,
        max_image_edge=max_image_edge,
        jpeg_quality=jpeg_quality
    )

    last_error = None
    parsed = None
    finish_reason = None

    # -----------------------------------------------------
    # Attempt 1: detailed prompt
    # -----------------------------------------------------

    try:

        raw_response, finish_reason = _send_vision_request(
            client=client,
            model=model,
            image_base64=image_base64,
            prompt=VISION_PROMPT,
            max_tokens=6000,
            max_retries=max_retries,
            backoff_base=backoff_base
        )

        parsed = _extract_json(raw_response)

    except (ValueError, json.JSONDecodeError) as error:

        last_error = error

        logger.warning(
            "Detailed response for page %s was invalid JSON. "
            "Finish reason: %s. Retrying with compact prompt.",
            page_number,
            finish_reason
        )

    # -----------------------------------------------------
    # Attempt 2: compact prompt
    # -----------------------------------------------------

    if parsed is None:

        try:

            raw_response, finish_reason = _send_vision_request(
                client=client,
                model=model,
                image_base64=image_base64,
                prompt=COMPACT_VISION_PROMPT,
                max_tokens=4000,
                max_retries=max_retries,
                backoff_base=backoff_base
            )

            parsed = _extract_json(raw_response)

        except (ValueError, json.JSONDecodeError) as error:

            last_error = error

            logger.error(
                "Compact response for page %s was also invalid. "
                "Finish reason: %s",
                page_number,
                finish_reason
            )

    if parsed is None:

        raise ValueError(
            f"Unable to obtain valid JSON for PDF page "
            f"{page_number}. "
            f"Last error: {last_error}. "
            f"Finish reason: {finish_reason}"
        )

    parsed = _normalize_analysis(parsed)

    # -----------------------------------------------------
    # Construct page record
    # -----------------------------------------------------

    record = {
        "page_number": page_number,
        "pdf_name": pdf_name,
        "pdf_sha256": pdf_sha256,
        "sheet_title": parsed["sheet_title"],
        "drawing_number": parsed["drawing_number"],
        "bay_or_feeder": parsed["bay_or_feeder"],
        "device_codes": parsed["device_codes"],
        "relay_models": parsed["relay_models"],
        "terminal_blocks": parsed["terminal_blocks"],
        "wire_tags": parsed["wire_tags"],
        "power_rails": parsed["power_rails"],
        "contact_states": parsed["contact_states"],
        "circuits": parsed["circuits"],
        "page_summary": parsed["page_summary"],
        "illegible_or_uncertain": parsed["illegible_or_uncertain"],
        "image_path": str(image_path),
        "vision_model": model,
        "finish_reason": finish_reason,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    logger.info(
        "Successfully analysed page %s: %s",
        page_number,
        record["sheet_title"]
    )

    return record


# ---------------------------------------------------------
# PROGRESS CALLBACK
# ---------------------------------------------------------

def _report_progress(
    callback,
    completed: int,
    total: int,
    message: str
) -> None:
    """
    Report progress if a callback was supplied.

    Supports callbacks accepting:
    callback(completed, total, message)
    or callback(completed, total)
    or callback(completed)
    """

    if callback is None:
        return

    try:
        callback(completed, total, message)

    except TypeError:

        try:
            callback(completed, total)

        except TypeError:
            callback(completed)


# ---------------------------------------------------------
# MAIN PDF INGESTION FUNCTION
# ---------------------------------------------------------

def ingest_pdf(
    pdf_bytes: bytes,
    api_key: str,
    vision_model: str,
    progress_callback=None,
    request_delay: float = DEFAULT_REQUEST_DELAY,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base: float = 2.0,
    dpi: int = DEFAULT_DPI,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    max_pages: int = MAX_PAGES,
    pdf_name: str = "uploaded_schematic.pdf"
) -> dict[str, Any]:
    """
    Main PDF ingestion function.

    Processes up to max_pages pages.

    Each successfully analysed page is cached immediately.
    If processing stops due to an error, completed pages remain
    available for reuse on the next run.

    Returns:
        {
            "pdf_sha256": "...",
            "pdf_name": "...",
            "total_pdf_pages": 350,
            "page_count": 300,
            "pages": [...],
            "vision_model": "...",
            "max_pages": 300,
            "created_at": "..."
        }
    """

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    if not api_key:
        raise ValueError("Groq API key is missing.")

    if not vision_model:
        raise ValueError("Vision model name is missing.")

    if max_pages < 1:
        raise ValueError("max_pages must be at least 1.")

    # -----------------------------------------------------
    # PDF identity and cache folders
    # -----------------------------------------------------

    pdf_sha256 = calculate_sha256(pdf_bytes)

    cache_folder = get_cache_folder(pdf_sha256)

    page_cache_folder = get_page_cache_folder(pdf_sha256)

    image_folder = cache_folder / "page_images"
    image_folder.mkdir(parents=True, exist_ok=True)

    full_cache_file = cache_folder / "index.json"

    # -----------------------------------------------------
    # Read PDF information
    # -----------------------------------------------------

    try:

        pdf_document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        total_pdf_pages = len(pdf_document)

        pdf_document.close()

    except Exception as error:

        raise RuntimeError(
            f"Unable to open uploaded PDF: {error}"
        ) from error

    pages_to_process = min(
        total_pdf_pages,
        max_pages
    )

    logger.info(
        "Starting ingestion: %s pages available; "
        "%s pages selected.",
        total_pdf_pages,
        pages_to_process
    )

    # -----------------------------------------------------
    # Check complete cache
    # -----------------------------------------------------

    existing_full_cache = safe_json_load(full_cache_file)

    if existing_full_cache:

        cached_pages = existing_full_cache.get("pages", [])

        cache_is_valid = (
            existing_full_cache.get("vision_model") == vision_model
            and existing_full_cache.get("page_count") == pages_to_process
            and len(cached_pages) == pages_to_process
            and all(
                Path(page.get("image_path", "")).exists()
                for page in cached_pages
            )
        )

        if cache_is_valid:

            logger.info(
                "Complete PDF analysis found in cache. Reusing it."
            )

            return existing_full_cache

    # -----------------------------------------------------
    # Create Groq client
    # -----------------------------------------------------

    client = Groq(api_key=api_key)

    processed_pages = []

    # -----------------------------------------------------
    # Process pages one by one
    # -----------------------------------------------------

    for page_number in range(1, pages_to_process + 1):

        page_cache_file = (
            page_cache_folder
            / f"page_{page_number:04d}.json"
        )

        image_path = (
            image_folder
            / f"page_{page_number:04d}.jpg"
        )

        # -------------------------------------------------
        # Reuse cached page if valid
        # -------------------------------------------------

        cached_record = safe_json_load(page_cache_file)

        if (
            cached_record
            and cached_record.get("vision_model") == vision_model
            and Path(cached_record.get("image_path", "")).exists()
        ):

            logger.info(
                "Page %s already analysed. Reusing cache.",
                page_number
            )

            processed_pages.append(cached_record)

            _report_progress(
                progress_callback,
                page_number,
                pages_to_process,
                f"Reused cached page {page_number}"
            )

            continue

        # -------------------------------------------------
        # Render page if image is not already available
        # -------------------------------------------------

        if not image_path.exists():

            try:

                with fitz.open(
                    stream=pdf_bytes,
                    filetype="pdf"
                ) as pdf_document:

                    page = pdf_document.load_page(
                        page_number - 1
                    )

                    zoom = dpi / 72.0

                    pixmap = page.get_pixmap(
                        matrix=fitz.Matrix(zoom, zoom),
                        alpha=False
                    )

                    image = Image.frombytes(
                        "RGB",
                        [pixmap.width, pixmap.height],
                        pixmap.samples
                    )

                    image.save(
                        image_path,
                        format="JPEG",
                        quality=jpeg_quality,
                        optimize=True
                    )

            except Exception as error:

                logger.exception(
                    "Unable to render page %s",
                    page_number
                )

                raise RuntimeError(
                    f"Failed to render PDF page {page_number}: {error}"
                ) from error

        # -------------------------------------------------
        # Analyse page
        # -------------------------------------------------

        try:

            record = _analyze_page(
                client=client,
                image_path=str(image_path),
                page_number=page_number,
                model=vision_model,
                pdf_sha256=pdf_sha256,
                pdf_name=pdf_name,
                max_image_edge=max_image_edge,
                jpeg_quality=jpeg_quality,
                max_retries=max_retries,
                backoff_base=backoff_base
            )

            # Save immediately after successful analysis.
            safe_json_save(
                page_cache_file,
                record
            )

            processed_pages.append(record)

            logger.info(
                "Page %s of %s completed.",
                page_number,
                pages_to_process
            )

            _report_progress(
                progress_callback,
                page_number,
                pages_to_process,
                f"Analysed page {page_number} of {pages_to_process}"
            )

        except Exception as error:

            logger.exception(
                "Analysis failed on page %s.",
                page_number
            )

            # Do not delete previous successful page caches.
            raise RuntimeError(
                f"PDF analysis stopped at page {page_number}. "
                f"Previously completed pages have been saved and "
                f"will be reused when you run ingestion again. "
                f"Error: {error}"
            ) from error

        # -------------------------------------------------
        # Respect API request delay
        # -------------------------------------------------

        if page_number < pages_to_process and request_delay > 0:

            time.sleep(request_delay)

    # -----------------------------------------------------
    # Build final index
    # -----------------------------------------------------

    index_data = {
        "pdf_sha256": pdf_sha256,
        "pdf_name": pdf_name,
        "total_pdf_pages": total_pdf_pages,
        "page_count": len(processed_pages),
        "pages": processed_pages,
        "vision_model": vision_model,
        "max_pages": max_pages,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    # Save complete index.
    safe_json_save(
        full_cache_file,
        index_data
    )

    logger.info(
        "PDF ingestion completed successfully. "
        "%s pages analysed.",
        len(processed_pages)
    )

    return index_data


# ---------------------------------------------------------
# OPTIONAL CACHE MANAGEMENT
# ---------------------------------------------------------

def clear_pdf_cache(pdf_sha256: str) -> bool:
    """
    Delete cached data for one PDF.

    Returns True if cache existed and was removed.
    """

    import shutil

    folder = CACHE_DIR / pdf_sha256

    if not folder.exists():
        return False

    shutil.rmtree(folder)

    logger.info(
        "Cache deleted for PDF %s",
        pdf_sha256
    )

    return True


def get_cached_index(pdf_sha256: str) -> Optional[dict]:
    """Retrieve a previously saved complete PDF index."""

    cache_file = (
        CACHE_DIR
        / pdf_sha256
        / "index.json"
    )

    return safe_json_load(cache_file)
