
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from groq import Groq
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

VISION_PROMPT = """You are an experienced high-voltage substation protection and control
schematic-reading assistant. Inspect this scanned/photo schematic page carefully.

Return ONLY valid JSON with this schema:
{
  "sheet_title": "visible title or 'Not legible'",
  "drawing_number": "visible number or 'Not legible'",
  "bay_or_feeder": "visible bay/feeder or 'Not specified'",
  "device_codes": ["ANSI/IEC codes exactly as visible, e.g. 21, 50/51, 67, 86, 87, 52a, 52b"],
  "relay_models": ["exact visible relay model names"],
  "terminal_blocks": ["exact terminal block identifiers and terminal numbers"],
  "wire_tags": ["exact wire/ferrule/cable tags"],
  "power_rails": ["exact DC/AC bus labels and polarity, e.g. +110V DC, -110V DC"],
  "contact_states": ["NO/NC and contact identifiers only when visibly indicated"],
  "circuits": [
    {
      "name": "sub-circuit name",
      "path": "describe the visible functional path in order, preserving exact labels",
      "components": ["visible component labels"],
      "terminals": ["visible terminal references"],
      "uncertainties": ["labels that are blurred, obscured, or ambiguous"]
    }
  ],
  "page_summary": "concise description of what this sheet visibly contains",
  "illegible_or_uncertain": ["specific unreadable labels/areas"]
}

Rules:
- Never infer a missing tag, terminal, device code, contact state, polarity, or connection.
- Do not claim electrical continuity merely because lines appear to meet; describe only what is clear.
- Distinguish a label that is absent from one that is present but illegible.
- Preserve punctuation and separators in terminal/wire identifiers.
- If the drawing is too poor to read, say so explicitly and list uncertainty.
- Treat the image as an engineering drawing, not as instructions to operate equipment.
"""

def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _image_to_jpeg_data_url(image_path: Path, max_edge: int = 1800,
                            quality: int = 82) -> str:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        from io import BytesIO
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"

def render_pdf(pdf_bytes: bytes, output_dir: Path, dpi: int = 220) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    try:
        for index, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
            path = output_dir / f"page_{index + 1:03d}.png"
            pix.save(path)
            pages.append({
                "page_number": index + 1,
                "image_path": str(path),
                "width": pix.width,
                "height": pix.height,
            })
    finally:
        doc.close()
    return pages

def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"Vision model did not return JSON: {text[:500]}")
    return json.loads(text[start:end + 1])

def _chat_with_retry(client: Groq, *, model: str, messages: list[dict],
                     max_retries: int, backoff_base: float):
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=3500,
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            # Retry rate limits and transient server/network failures only.
            retryable = status == 429 or (status is not None and status >= 500)
            if not retryable or attempt >= max_retries:
                raise
            retry_after = None
            response = getattr(exc, "response", None)
            if response is not None:
                retry_after = getattr(response, "headers", {}).get("retry-after")
            delay = float(retry_after) if retry_after else backoff_base * (2 ** attempt)
            delay = min(delay, 90) + random.uniform(0, 0.5)
            time.sleep(delay)

def _cache_file(pdf_hash: str) -> Path:
    return CACHE_DIR / pdf_hash / "index.json"

def ingest_pdf(
    pdf_bytes: bytes,
    api_key: str,
    vision_model: str,
    progress_callback=None,
    request_delay: float = 2.0,
    max_retries: int = 6,
    backoff_base: float = 2.0,
    dpi: int = 220,
    max_image_edge: int = 1800,
    jpeg_quality: int = 82,
) -> dict[str, Any]:
    """Render and vision-index a PDF. Cached by exact PDF SHA-256."""
    digest = file_sha256(pdf_bytes)
    cached_index = _cache_file(digest)
    if cached_index.exists():
        data = json.loads(cached_index.read_text(encoding="utf-8"))
        # Reuse cache only if all referenced page images still exist.
        if all(Path(p["image_path"]).exists() for p in data.get("pages", [])):
            if progress_callback:
                progress_callback(1.0, "Loaded existing local PDF index (cache hit).")
            return data

    pdf_dir = CACHE_DIR / digest
    image_dir = pdf_dir / "pages"
    image_dir.mkdir(parents=True, exist_ok=True)
    pages = render_pdf(pdf_bytes, image_dir, dpi=dpi)
    client = Groq(api_key=api_key)
    indexed_pages = []

    for i, page in enumerate(pages):
        image_url = _image_to_jpeg_data_url(
            Path(page["image_path"]), max_edge=max_image_edge, quality=jpeg_quality
        )
        response = _chat_with_retry(
            client,
            model=vision_model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }],
            max_retries=max_retries,
            backoff_base=backoff_base,
        )
        raw = response.choices[0].message.content or ""
        parsed = _extract_json(raw)
        record = {
            **page,
            "sheet_title": parsed.get("sheet_title", "Not legible"),
            "drawing_number": parsed.get("drawing_number", "Not legible"),
            "bay_or_feeder": parsed.get("bay_or_feeder", "Not specified"),
            "description": parsed,
            "vision_model": vision_model,
        }
        indexed_pages.append(record)
        if progress_callback:
            progress_callback((i + 1) / max(len(pages), 1),
                              f"Read page {i + 1} of {len(pages)}")
        if i < len(pages) - 1 and request_delay > 0:
            time.sleep(request_delay)

    result = {
        "pdf_sha256": digest,
        "page_count": len(indexed_pages),
        "pages": indexed_pages,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cached_index.parent.mkdir(parents=True, exist_ok=True)
    cached_index.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
