
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time

from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import fitz
from groq import Groq
from PIL import Image
from dotenv import load_dotenv


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_DIR / "cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Maximum number of PDF pages to process.
MAX_PAGES = int(os.getenv("MAX_PAGES", "300"))

DEFAULT_DPI = int(os.getenv("RENDER_DPI", "220"))
DEFAULT_MAX_IMAGE_EDGE = int(os.getenv("MAX_IMAGE_EDGE", "1800"))
DEFAULT_JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "82"))


# ============================================================
# VISION PROMPT
# ============================================================

VISION_PROMPT = """
You are an experienced high-voltage substation protection and control
schematic-reading assistant.

Carefully inspect the supplied scanned or image-based electrical schematic.

Return ONLY valid JSON using this structure:

{
  "sheet_title": "Visible title or Not legible",
  "drawing_number": "Visible drawing number or Not legible",
  "bay_or_feeder": "Visible bay/feeder or Not specified",

  "device_codes": [
    "ANSI/IEC codes exactly as visible, e.g. 21, 50/51, 67, 86, 87, 52a, 52b"
  ],

  "relay_models": [
    "Exact visible relay model names"
  ],

  "terminal_blocks": [
    "Exact terminal block identifiers and terminal numbers"
  ],

  "wire_tags": [
    "Exact wire, ferrule and cable tags"
  ],

  "power_rails": [
    "Exact DC/AC bus labels and polarity, e.g. +110V DC, -110V DC"
  ],

  "contact_states": [
    "NO/NC and contact identifiers only when visibly indicated"
  ],

  "circuits": [
    {
      "name": "Sub-circuit name",
      "path": "Describe the visible functional path in order, preserving exact labels",
      "components": [
        "Visible component labels"
      ],
      "terminals": [
        "Visible terminal references"
      ],
      "uncertainties": [
        "Labels that are blurred, obscured or ambiguous"
      ]
    }
  ],

  "page_summary": "Concise description of what this sheet visibly contains",

  "illegible_or_uncertain": [
    "Specific unreadable labels or areas"
  ]
}

IMPORTANT RULES:

1. Never invent a missing tag, terminal, device code, contact state,
   polarity or electrical connection.

2. Do not claim electrical continuity merely because lines appear to meet.

3. Distinguish between a label that is absent and one that is present
   but illegible.

4. Preserve punctuation and separators in terminal and wire identifiers.

5. If the drawing quality is poor, explicitly report the uncertainty.

6. Identify visible circuit paths in their apparent sequence.

7. Do not assume that a contact is operated or that a relay has tripped
   unless the drawing explicitly establishes this.

8. Treat the image as an engineering drawing, not as instructions
   to operate electrical equipment.

9. Return valid JSON only. Do not include Markdown or explanations
   outside the JSON object.
"""


# ============================================================
# BASIC UTILITIES
# ============================================================

def file_sha256(data: bytes) -> str:
    """Calculate SHA-256 hash of uploaded PDF."""

    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON safely using a temporary file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    temp_path.replace(path)


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    """Read JSON safely."""

    if not path.exists():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _report_progress(callback, progress: float, message: str):
    """Safely report progress to Streamlit."""

    if callback:
        callback(
            max(0.0, min(float(progress), 1.0)),
            message
        )


# ============================================================
# PDF RENDERING
# ============================================================

def render_pdf(
    pdf_bytes: bytes,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
    max_pages: int = MAX_PAGES
) -> list[dict[str, Any]]:
    """
    Render PDF pages into PNG images.

    Processes up to max_pages pages.
    Page numbering starts from 1.
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    try:

        total_pages = len(doc)

        pages_to_render = min(
            total_pages,
            max_pages
        )

        for index in range(pages_to_render):

            page = doc.load_page(index)

            pix = page.get_pixmap(
                matrix=fitz.Matrix(
                    dpi / 72,
                    dpi / 72
                ),
                alpha=False
            )

            image_path = output_dir / f"page_{index + 1:03d}.png"

            pix.save(str(image_path))

            pages.append({
                "page_number": index + 1,
                "image_path": str(image_path),
                "width": pix.width,
                "height": pix.height
            })

    finally:
        doc.close()

    return pages


# ============================================================
# IMAGE CONVERSION
# ============================================================

def _image_to_jpeg_data_url(
    image_path: Path,
    max_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    quality: int = DEFAULT_JPEG_QUALITY
) -> str:
    """
    Convert rendered schematic image to compressed JPEG data URL.

    Reduces image size before sending it to Groq.
    """

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        image.thumbnail(
            (max_edge, max_edge),
            Image.Resampling.LANCZOS
        )

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality,
            optimize=True
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


# ============================================================
# JSON EXTRACTION
# ============================================================

def _extract_json(text: str) -> dict[str, Any]:
    """
    Extract JSON from Groq response.

    Handles responses containing Markdown code fences.
    """

    if not text:
        raise ValueError("Vision model returned an empty response.")

    text = text.strip()

    # Remove Markdown fences if present.
    if text.startswith("```"):

        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end < start:

        raise ValueError(
            f"Vision model did not return valid JSON: {text[:500]}"
        )

    extracted = text[start:end + 1]

    try:

        result = json.loads(extracted)

    except json.JSONDecodeError as exc:

        raise ValueError(
            f"Could not decode vision model JSON: {exc}"
        ) from exc

    if not isinstance(result, dict):

        raise ValueError(
            "Vision response must be a JSON object."
        )

    return result


# ============================================================
# GROQ REQUEST WITH RETRY
# ============================================================

def _chat_with_retry(
    client: Groq,
    *,
    model: str,
    messages: list[dict],
    max_retries: int = 6,
    backoff_base: float = 2.0
):
    """
    Send request to Groq.

    Handles:
    - HTTP 429 rate limits
    - HTTP 5xx server errors
    - Temporary connection and timeout errors
    """

    for attempt in range(max_retries + 1):

        try:

            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=3500
            )

        except Exception as exc:

            status = getattr(
                exc,
                "status_code",
                None
            )

            error_name = type(exc).__name__.lower()

            retryable = (
                status == 429
                or status == 408
                or (status is not None and status >= 500)
                or "connection" in error_name
                or "timeout" in error_name
            )

            if not retryable or attempt >= max_retries:
                raise

            retry_after = None

            response = getattr(
                exc,
                "response",
                None
            )

            if response is not None:

                headers = getattr(
                    response,
                    "headers",
                    {}
                )

                retry_after = headers.get("retry-after")

            if retry_after:

                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = backoff_base * (2 ** attempt)

            else:

                delay = backoff_base * (2 ** attempt)

            delay = min(delay, 90)

            delay += random.uniform(0, 0.5)

            print(
                f"Groq temporary error. "
                f"Retry {attempt + 1}/{max_retries} "
                f"after {delay:.1f} seconds."
            )

            time.sleep(delay)


# ============================================================
# CACHE UTILITIES
# ============================================================

def _cache_file(pdf_hash: str) -> Path:

    return CACHE_DIR / pdf_hash / "index.json"


def _page_cache_file(
    pdf_hash: str,
    page_number: int
) -> Path:

    return (
        CACHE_DIR
        / pdf_hash
        / "page_index"
        / f"page_{page_number:04d}.json"
    )


def _load_cached_page(
    pdf_hash: str,
    page_number: int,
    image_path: Path,
    vision_model: str
) -> Optional[dict[str, Any]]:
    """
    Load previously processed page information.

    A cached page is reused only when:
    - Its JSON file exists.
    - Its rendered image exists.
    - Its vision model matches the selected model.
    """

    cache_path = _page_cache_file(
        pdf_hash,
        page_number
    )

    cached = _read_json(cache_path)

    if not cached:
        return None

    if cached.get("vision_model") != vision_model:
        return None

    if not image_path.exists():
        return None

    record = cached.get("record")

    if not isinstance(record, dict):
        return None

    record["image_path"] = str(image_path)

    return record


def _save_cached_page(
    pdf_hash: str,
    page_record: dict[str, Any]
) -> None:
    """Save each successfully processed page separately."""

    page_number = int(
        page_record["page_number"]
    )

    cache_path = _page_cache_file(
        pdf_hash,
        page_number
    )

    _write_json(
        cache_path,
        {
            "vision_model": page_record["vision_model"],
            "record": page_record
        }
    )


# ============================================================
# PROCESS ONE PDF PAGE
# ============================================================

def _analyze_page(
    client: Groq,
    page: dict[str, Any],
    vision_model: str,
    max_retries: int,
    backoff_base: float,
    max_image_edge: int,
    jpeg_quality: int
) -> dict[str, Any]:
    """Send one rendered page to the Groq vision model."""

    image_path = Path(page["image_path"])

    image_url = _image_to_jpeg_data_url(
        image_path,
        max_edge=max_image_edge,
        quality=jpeg_quality
    )

    response = _chat_with_retry(
        client,
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": VISION_PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }
                ]
            }
        ],
        max_retries=max_retries,
        backoff_base=backoff_base
    )

    raw_response = (
        response.choices[0].message.content or ""
    )

    parsed = _extract_json(raw_response)

    record = {
        **page,

        "sheet_title": parsed.get(
            "sheet_title",
            "Not legible"
        ),

        "drawing_number": parsed.get(
            "drawing_number",
            "Not legible"
        ),

        "bay_or_feeder": parsed.get(
            "bay_or_feeder",
            "Not specified"
        ),

        "description": parsed,

        "vision_model": vision_model
    }

    return record


# ============================================================
# MAIN PDF INGESTION FUNCTION
# ============================================================

def ingest_pdf(
    pdf_bytes: bytes,
    api_key: str,
    vision_model: str,

    progress_callback=None,

    request_delay: float = 2.0,
    max_retries: int = 6,
    backoff_base: float = 2.0,

    dpi: int = DEFAULT_DPI,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,

    max_pages: int = MAX_PAGES,
    pdf_name: str = "uploaded_schematic.pdf"
) -> dict[str, Any]:
    """
    Render and vision-index a PDF.

    Features:
    - Supports up to 300 pages by default.
    - Sequential Groq vision requests.
    - Exponential backoff for temporary failures.
    - Per-page caching.
    - Resumes previously completed pages.
    - SHA-256 based PDF identification.
    - Streamlit progress callback support.

    Compatible with the original app.py and the revised app.py
    that passes pdf_name and max_pages.
    """

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    if not api_key:
        raise ValueError("Groq API key is missing.")

    if not vision_model:
        raise ValueError("Groq vision model is not specified.")

    if max_pages < 1:
        raise ValueError("max_pages must be at least 1.")

    max_pages = min(
        int(max_pages),
        MAX_PAGES
    )

    # --------------------------------------------------------
    # 1. IDENTIFY PDF
    # --------------------------------------------------------

    digest = file_sha256(pdf_bytes)

    pdf_dir = CACHE_DIR / digest

    image_dir = pdf_dir / "pages"

    image_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 2. CHECK PDF PAGE COUNT
    # --------------------------------------------------------

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:

        total_pdf_pages = len(document)

    finally:

        document.close()

    if total_pdf_pages == 0:
        raise ValueError("The uploaded PDF contains no pages.")

    pages_to_process = min(
        total_pdf_pages,
        max_pages
    )

    # --------------------------------------------------------
    # 3. CHECK FULL INDEX CACHE
    # --------------------------------------------------------

    full_cache = _cache_file(digest)

    if full_cache.exists():

        cached_index = _read_json(full_cache)

        if cached_index:

            cached_pages = cached_index.get(
                "pages",
                []
            )

            cache_is_complete = (
                len(cached_pages) == pages_to_process
                and all(
                    Path(p["image_path"]).exists()
                    for p in cached_pages
                )
                and all(
                    p.get("vision_model") == vision_model
                    for p in cached_pages
                )
            )

            if cache_is_complete:

                _report_progress(
                    progress_callback,
                    1.0,
                    f"Loaded cached index: {pages_to_process} pages."
                )

                return cached_index

    # --------------------------------------------------------
    # 4. RENDER PDF PAGES
    # --------------------------------------------------------

    _report_progress(
        progress_callback,
        0.01,
        f"Rendering {pages_to_process} PDF pages..."
    )

    pages = render_pdf(
        pdf_bytes=pdf_bytes,
        output_dir=image_dir,
        dpi=dpi,
        max_pages=pages_to_process
    )

    if not pages:
        raise ValueError("No PDF pages could be rendered.")

    # --------------------------------------------------------
    # 5. INITIALIZE GROQ
    # --------------------------------------------------------

    client = Groq(
        api_key=api_key
    )

    indexed_pages = []

    total_pages = len(pages)

    # --------------------------------------------------------
    # 6. PROCESS PAGES SEQUENTIALLY
    # --------------------------------------------------------

    for index, page in enumerate(pages):

        page_number = page["page_number"]

        image_path = Path(
            page["image_path"]
        )

        # -----------------------------------------------
        # Check whether this page is already indexed.
        # -----------------------------------------------

        cached_record = _load_cached_page(
            pdf_hash=digest,
            page_number=page_number,
            image_path=image_path,
            vision_model=vision_model
        )

        if cached_record:

            record = cached_record

            status_message = (
                f"Page {page_number}/{total_pages}: "
                f"Loaded from cache."
            )

        else:

            status_message = (
                f"Analyzing page {page_number}/{total_pages} "
                f"using Groq Vision..."
            )

            _report_progress(
                progress_callback,
                index / total_pages,
                status_message
            )

            # -------------------------------------------
            # Analyze the current page.
            # -------------------------------------------

            record = _analyze_page(
                client=client,
                page=page,
                vision_model=vision_model,
                max_retries=max_retries,
                backoff_base=backoff_base,
                max_image_edge=max_image_edge,
                jpeg_quality=jpeg_quality
            )

            # -------------------------------------------
            # Save completed page immediately.
            # -------------------------------------------

            _save_cached_page(
                pdf_hash=digest,
                page_record=record
            )

            # -------------------------------------------
            # Delay between actual API requests.
            # -------------------------------------------

            if (
                request_delay > 0
                and index < total_pages - 1
            ):

                time.sleep(request_delay)

        indexed_pages.append(record)

        # -----------------------------------------------
        # Update progress.
        # -----------------------------------------------

        progress = (index + 1) / total_pages

        _report_progress(
            progress_callback,
            progress,
            (
                f"Completed page {page_number} "
                f"of {total_pages}."
            )
        )

    # --------------------------------------------------------
    # 7. BUILD FINAL INDEX
    # --------------------------------------------------------

    result = {
        "pdf_sha256": digest,

        "pdf_name": pdf_name,

        "total_pdf_pages": total_pdf_pages,

        "page_count": len(indexed_pages),

        "pages": indexed_pages,

        "vision_model": vision_model,

        "max_pages": max_pages,

        "created_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
    }

    # --------------------------------------------------------
    # 8. SAVE FINAL INDEX
    # --------------------------------------------------------

    _write_json(
        full_cache,
        result
    )

    _report_progress(
        progress_callback,
        1.0,
        f"Completed indexing {len(indexed_pages)} pages."
    )

    return result
