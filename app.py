
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingestion import ingest_pdf
from rag_engine import SchematicRAG, diagnose_fault

load_dotenv()
st.set_page_config(page_title="Grid Station P&C Troubleshooting RAG",
                   page_icon="⚡", layout="wide")

st.title("⚡ Grid Station Protection & Control Fault Troubleshooting")
st.caption("Vision-indexed schematic assistant • local embeddings • Groq inference")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Groq API key", value=os.getenv("GROQ_API_KEY", ""),
        type="password", help="Can also be set in the .env file."
    )
    vision_model = st.text_input(
        "Groq vision model",
        value=os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    )
    reasoning_model = st.text_input(
        "Groq reasoning model",
        value=os.getenv("GROQ_REASONING_MODEL", "openai/gpt-oss-120b")
    )
    embedding_model = st.text_input(
        "Local embedding model",
        value=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    top_k = st.slider("Retrieved pages (top-k)", 1, 8,
                      int(os.getenv("TOP_K", "4")))
    request_delay = st.number_input(
        "Delay between vision requests (seconds)", min_value=0.0,
        max_value=30.0, value=float(os.getenv("GROQ_REQUEST_DELAY_SECONDS", "2"))
    )
    include_images = st.checkbox(
        "Send up to 3 matching page images for visual cross-check",
        value=False
    )
    st.caption("The embedding model downloads locally on first run.")

if "index_data" not in st.session_state:
    st.session_state.index_data = None
if "rag" not in st.session_state:
    st.session_state.rag = None
if "indexed_hash" not in st.session_state:
    st.session_state.indexed_hash = None

st.subheader("1. Upload protection & control schematic PDF")
uploaded = st.file_uploader("Scanned or image-based PDF", type=["pdf"])
if uploaded:
    st.info(f"File: {uploaded.name} • {uploaded.size / (1024 * 1024):.2f} MB")
    if st.button("Render and index schematic", type="primary", use_container_width=True):
        if not api_key:
            st.error("Enter your Groq API key in the sidebar or set GROQ_API_KEY in .env.")
        else:
            progress = st.progress(0)
            status = st.empty()
            try:
                index_data = ingest_pdf(
                    uploaded.getvalue(),
                    api_key=api_key,
                    vision_model=vision_model,
                    progress_callback=lambda p, msg: (progress.progress(min(p, 1.0)), status.write(msg)),
                    request_delay=request_delay,
                    max_retries=int(os.getenv("GROQ_MAX_RETRIES", "6")),
                    backoff_base=float(os.getenv("GROQ_BACKOFF_BASE_SECONDS", "2")),
                    dpi=int(os.getenv("RENDER_DPI", "220")),
                    max_image_edge=int(os.getenv("MAX_IMAGE_EDGE", "1800")),
                    jpeg_quality=int(os.getenv("JPEG_QUALITY", "82")),
                )
                status.success(f"Vision indexing complete: {index_data['page_count']} pages.")
                with st.spinner("Loading local embedding model and indexing pages..."):
                    rag = SchematicRAG(embedding_model)
                    rag.index_pages(index_data)
                st.session_state.index_data = index_data
                st.session_state.rag = rag
                st.session_state.indexed_hash = index_data["pdf_sha256"]
                st.success("Schematic is ready for troubleshooting.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
                st.caption(
                    "If the error says model_not_found or unsupported image input, "
                    "select a currently enabled Groq vision model in the sidebar. "
                    "The model identifier in .env.example is a configurable starting value."
                )

if st.session_state.index_data:
    data = st.session_state.index_data
    st.success(f"Loaded index: {data['page_count']} PDF pages • SHA-256 {data['pdf_sha256'][:12]}…")
    with st.expander("View indexed sheet register"):
        for p in data["pages"]:
            st.write(
                f"**PDF page {p['page_number']}** — {p.get('sheet_title', 'Untitled')} "
                f" | Drawing: {p.get('drawing_number', 'Not legible')} "
                f"| Bay: {p.get('bay_or_feeder', 'Not specified')}"
            )

    st.divider()
    st.subheader("2. Describe the fault or symptom")
    fault = st.text_area(
        "Fault description",
        placeholder='Example: "132 kV Feeder 2 tripped on Zone-1 distance protection, '
                    '86 lockout operated, breaker failed to reclose."',
        height=120
    )
    if st.button("Retrieve schematics and generate troubleshooting report",
                 type="primary", use_container_width=True):
        if not fault.strip():
            st.warning("Enter a fault description first.")
        elif not api_key:
            st.error("Enter your Groq API key.")
        else:
            try:
                rag = st.session_state.rag or SchematicRAG(embedding_model)
                with st.spinner("Searching relevant schematic sheets..."):
                    matches = rag.retrieve(fault, data["pdf_sha256"], top_k=top_k)
                if not matches:
                    st.warning("No matching pages found in this PDF.")
                else:
                    with st.spinner("Generating evidence-grounded troubleshooting report..."):
                        report = diagnose_fault(
                            fault, matches, api_key, reasoning_model=reasoning_model,
                            vision_model=vision_model, include_images=include_images
                        )
                    st.subheader("3. Troubleshooting report")
                    st.markdown(report)
                    st.subheader("4. Retrieved schematic evidence")
                    for m in matches:
                        meta = m["metadata"]
                        page_no = meta["page_number"]
                        with st.expander(
                            f"PDF page {page_no} — {meta.get('sheet_title') or 'Sheet title not identified'} "
                            f"(retrieval distance: {m['distance']:.3f})",
                            expanded=True
                        ):
                            st.caption(
                                f"Drawing: {meta.get('drawing_number') or 'Not identified'} "
                                f" • Bay/feeder: {meta.get('bay_or_feeder') or 'Not identified'}"
                            )
                            image_path = Path(meta["image_path"])
                            if image_path.exists():
                                st.image(str(image_path), caption=f"Original rendered PDF page {page_no}",
                                         use_container_width=True)
                            st.markdown("**Indexed page observations**")
                            st.code(m["document"], language="text")
            except Exception as exc:
                st.error(f"Diagnosis failed: {exc}")
                st.caption("Check the selected Groq model IDs, API key, quota, and network connection.")

st.divider()
st.warning(
    "Engineering safety: This assistant can misread scanned drawings and must not be used "
    "as the sole basis for switching, isolation, protection changes, or return-to-service. "
    "Verify every cited label against the original approved drawing and relay records. "
    "Only authorized personnel should test equipment under approved switching, LOTO, "
    "proving-dead, and site procedures. Never open an energized CT secondary or bypass protection."
)
