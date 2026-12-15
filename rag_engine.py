
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "cache" / "chroma"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

DIAGNOSIS_SYSTEM_PROMPT = """You are a cautious protection-and-control engineering
troubleshooting assistant supporting qualified substation personnel.

Use ONLY the supplied schematic observations as evidence for schematic-specific
claims. You may explain general diagnostic logic, but label it as general guidance
and do not present it as confirmed wiring. Never invent page numbers, terminals,
wire tags, relay models, bus labels, contact states, or circuit paths.

Return a structured report with these headings:
1. Executive assessment
2. Probable causes (ranked; likelihood is qualitative, not a measured probability)
3. Exact schematic locations to inspect (PDF page/sheet, device code, terminal,
   wire/ferrule, busbar; write "not identified in uploaded drawings" when absent)
4. Step-by-step verification checklist
5. Evidence and citations (cite [PDF page N], quote exact visible labels)
6. Unknowns / drawing-quality limitations

For each cause, explain which retrieved evidence supports it and what evidence
would confirm or reject it. If a label is blurry/illegible, explicitly say so.
Do not assume a relay operated, contact changed state, or wire is connected unless
the indexed drawing explicitly shows it.

SAFETY: This is decision support, not an operating instruction. Do not instruct
users to defeat interlocks, bypass protection, short CT secondaries, bridge contacts,
or work on energized circuits. Before physical checks, require approved switching,
isolation, LOTO, proving dead, and site safety procedures. CT secondary circuits
must never be opened while primary current may flow. Measurements on live circuits
must only be performed by authorized persons under approved procedures.
"""

def _page_text(page: dict[str, Any]) -> str:
    d = page.get("description", {})
    return (
        f"PDF page: {page.get('page_number')}\n"
        f"Sheet title: {page.get('sheet_title')}\n"
        f"Drawing number: {page.get('drawing_number')}\n"
        f"Bay/feeder: {page.get('bay_or_feeder')}\n"
        f"Structured observations:\n{json.dumps(d, ensure_ascii=False, indent=2)}"
    )

class SchematicRAG:
    def __init__(self, embedding_model: str = "BAAI/bge-small-en-v1.5"):
        self.embedding_model_name = embedding_model
        self.embedder = SentenceTransformer(embedding_model)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_or_create_collection(
            name="grid_station_schematics",
            metadata={"hnsw:space": "cosine"},
        )

    def index_pages(self, index_data: dict[str, Any]) -> int:
        digest = index_data["pdf_sha256"]
        pages = index_data.get("pages", [])
        if not pages:
            return 0
        ids, docs, metas = [], [], []
        for page in pages:
            page_num = int(page["page_number"])
            ids.append(f"{digest}_page_{page_num}")
            docs.append(_page_text(page))
            metas.append({
                "pdf_sha256": digest,
                "page_number": page_num,
                "image_path": str(page["image_path"]),
                "sheet_title": str(page.get("sheet_title", ""))[:500],
                "drawing_number": str(page.get("drawing_number", ""))[:500],
                "bay_or_feeder": str(page.get("bay_or_feeder", ""))[:500],
            })
        embeddings = self.embedder.encode(docs, normalize_embeddings=True).tolist()
        # Upsert makes re-indexing the same PDF idempotent.
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas,
                               embeddings=embeddings)
        return len(ids)

    def retrieve(self, query: str, pdf_sha256: str, top_k: int = 4) -> list[dict[str, Any]]:
        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()
        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=max(1, top_k),
            where={"pdf_sha256": pdf_sha256},
            include=["documents", "metadatas", "distances"],
        )
        matches = []
        for i, doc in enumerate(result.get("documents", [[]])[0]):
            meta = result["metadatas"][0][i]
            matches.append({
                "document": doc,
                "metadata": meta,
                "distance": result["distances"][0][i],
            })
        return matches

def diagnose_fault(
    fault_description: str,
    matches: list[dict[str, Any]],
    api_key: str,
    reasoning_model: str = "openai/gpt-oss-120b",
    vision_model: str | None = None,
    include_images: bool = False,
    max_image_edge: int = 1500,
    jpeg_quality: int = 78,
) -> str:
    if not matches:
        return "No relevant schematic pages were retrieved. Re-index the PDF or broaden the fault description."

    context = "\n\n--- RETRIEVED SCHEMATIC PAGE ---\n\n".join(
        m["document"] for m in matches
    )
    user_content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            f"FAULT / SYMPTOM:\n{fault_description}\n\n"
            f"RETRIEVED SCHEMATIC EVIDENCE:\n{context}\n\n"
            "Prepare the requested report. Cite only the PDF page numbers shown above."
        )
    }]

    # Optional visual cross-check: max 3 page images in a single vision request.
    if include_images and vision_model:
        import base64
        from io import BytesIO
        from PIL import Image
        selected = matches[:3]
        for match in selected:
            path = Path(match["metadata"]["image_path"])
            if not path.exists():
                continue
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((max_image_edge, max_image_edge), Image.Resampling.LANCZOS)
                buf = BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            user_content.append({
                "type": "text",
                "text": f"Visual reference: PDF page {match['metadata']['page_number']}."
            })
            user_content.append({"type": "image_url", "image_url": {"url": data_url}})

    client = Groq(api_key=api_key)
    model = vision_model if include_images and vision_model else reasoning_model
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": DIAGNOSIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.15,
        max_tokens=5000,
    )
    return response.choices[0].message.content or "The model returned an empty report."
