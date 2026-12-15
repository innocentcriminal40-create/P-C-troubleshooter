
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ingestion import ingest_pdf
from rag_engine import SchematicRAG, diagnose_fault

load_dotenv()

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Grid Station P&C Troubleshooting Assistant",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Grid Station Protection & Control Fault Troubleshooting")
st.caption(
    "AI-powered schematic analysis and fault diagnosis "
    "using Groq Vision, RAG and local embeddings."
)

# ============================================================
# SESSION STATE
# ============================================================

if "index_data" not in st.session_state:
    st.session_state.index_data = None

if "rag" not in st.session_state:
    st.session_state.rag = None

if "indexed_hash" not in st.session_state:
    st.session_state.indexed_hash = None


# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================

with st.sidebar:

    st.header("Application Settings")

    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password"
    )

    vision_model = st.text_input(
        "Vision Model",
        value=os.getenv(
            "GROQ_VISION_MODEL",
            "qwen/qwen3.8-27b"
        )
    )

    reasoning_model = st.text_input(
        "Reasoning Model",
        value=os.getenv(
            "GROQ_REASONING_MODEL",
            "openai/gpt-oss-120b"
        )
    )

    embedding_model = st.text_input(
        "Embedding Model",
        value=os.getenv(
            "EMBEDDING_MODEL",
            "BAAI/bge-small-en-v1.5"
        )
    )

    top_k = st.slider(
        "Number of relevant schematic pages",
        min_value=1,
        max_value=8,
        value=int(os.getenv("TOP_K", "4"))
    )

    request_delay = st.number_input(
        "Delay between Groq requests (seconds)",
        min_value=0.0,
        max_value=30.0,
        value=float(
            os.getenv("GROQ_REQUEST_DELAY_SECONDS", "2")
        )
    )

    include_images = st.checkbox(
        "Include schematic images in diagnosis",
        value=False,
        help="Sends up to 3 retrieved page images to the vision model."
    )

    st.divider()

    st.caption(
        "Embeddings are generated locally. "
        "Groq is used for schematic interpretation and diagnosis."
    )


# ============================================================
# INPUT 1: PDF UPLOAD
# ============================================================

st.header("1. Upload Protection & Control Schematic")

uploaded_file = st.file_uploader(
    "Upload scanned or image-based PDF",
    type=["pdf"],
    key="schematic_pdf_upload"
)

if uploaded_file is not None:

    st.info(
        f"Selected PDF: {uploaded_file.name} "
        f"({uploaded_file.size / (1024 * 1024):.2f} MB)"
    )

    if st.button(
        "Render and Index Schematic PDF",
        type="primary",
        use_container_width=True
    ):

        if not api_key:

            st.error(
                "Please enter your Groq API key in the sidebar."
            )

        else:

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:

                pdf_bytes = uploaded_file.getvalue()

                # ------------------------------------------------
                # STEP 1: PDF RENDERING AND VISION INDEXING
                # ------------------------------------------------

                index_data = ingest_pdf(
                    pdf_bytes=pdf_bytes,
                    api_key=api_key,
                    vision_model=vision_model,

                    progress_callback=lambda progress, message: (
                        progress_bar.progress(
                            min(float(progress), 1.0)
                        ),
                        status_text.write(message)
                    ),

                    request_delay=request_delay,

                    max_retries=int(
                        os.getenv("GROQ_MAX_RETRIES", "6")
                    ),

                    backoff_base=float(
                        os.getenv(
                            "GROQ_BACKOFF_BASE_SECONDS",
                            "2"
                        )
                    ),

                    dpi=int(
                        os.getenv("RENDER_DPI", "220")
                    ),

                    max_image_edge=int(
                        os.getenv("MAX_IMAGE_EDGE", "1800")
                    ),

                    jpeg_quality=int(
                        os.getenv("JPEG_QUALITY", "82")
                    )
                )

                status_text.success(
                    f"Successfully processed "
                    f"{index_data['page_count']} PDF pages."
                )

                # ------------------------------------------------
                # STEP 2: LOCAL EMBEDDINGS AND CHROMADB INDEXING
                # ------------------------------------------------

                with st.spinner(
                    "Loading local embedding model and indexing schematics..."
                ):

                    rag = SchematicRAG(
                        embedding_model=embedding_model
                    )

                    rag.index_pages(index_data)

                # Store in session state

                st.session_state.index_data = index_data
                st.session_state.rag = rag
                st.session_state.indexed_hash = (
                    index_data["pdf_sha256"]
                )

                st.success(
                    "Schematic indexing completed successfully!"
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"PDF indexing failed: {error}"
                )

                st.info(
                    "Check your Groq API key, model availability, "
                    "internet connection and API quota."
                )


# ============================================================
# INDEX STATUS
# ============================================================

st.divider()

st.header("Schematic Index Status")

if st.session_state.index_data is not None:

    data = st.session_state.index_data

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Indexed Pages",
            data["page_count"]
        )

    with col2:
        st.success("Schematic database ready")

    with st.expander("View Indexed Schematic Register"):

        for page in data["pages"]:

            st.markdown(
                f"""
                **PDF Page:** {page['page_number']}

                **Sheet Title:** {page.get('sheet_title', 'Not identified')}

                **Drawing Number:** {page.get('drawing_number', 'Not identified')}

                **Bay / Feeder:** {page.get('bay_or_feeder', 'Not identified')}

                ---
                """
            )

else:

    st.warning(
        "No schematic PDF has been indexed yet. "
        "Upload and index a PDF to enable fault diagnosis."
    )


# ============================================================
# INPUT 2: FAULT DESCRIPTION
# IMPORTANT: THIS SECTION IS OUTSIDE THE INDEX CONDITION
# ============================================================

st.divider()

st.header("2. Describe the Observed Fault")

st.markdown(
    """
    Enter the fault, alarm, protection operation or abnormal
    condition observed at the grid station.
    """
)

with st.form(
    key="fault_diagnosis_form",
    clear_on_submit=False
):

    fault_description = st.text_area(
        "Fault Description",

        key="fault_description_input",

        placeholder=(
            "Example 1:\n"
            "132kV Feeder 2 tripped on Zone-1 distance protection. "
            "86 lock-out relay operated and circuit breaker failed "
            "to reclose.\n\n"

            "Example 2:\n"
            "Circuit breaker closing coil is not energizing from "
            "local or remote control.\n\n"

            "Example 3:\n"
            "Transformer differential protection operated and "
            "86T lockout relay is activated."
        ),

        height=180
    )

    diagnosis_submitted = st.form_submit_button(
        "Generate Fault Troubleshooting Report",

        type="primary",

        use_container_width=True,

        disabled=(
            st.session_state.index_data is None
        )
    )


# Always show the fault input status

if st.session_state.index_data is None:

    st.info(
        "You can enter the fault description above. "
        "The diagnosis button will become available after "
        "you upload and index the schematic PDF."
    )

else:

    st.success(
        "Schematic database is ready. "
        "You can submit your fault description."
    )


# ============================================================
# FAULT DIAGNOSIS AND RAG RETRIEVAL
# ============================================================

if diagnosis_submitted:

    if not fault_description.strip():

        st.warning(
            "Please enter a fault description before submitting."
        )

    elif not api_key:

        st.error(
            "Please enter your Groq API key in the sidebar."
        )

    else:

        try:

            index_data = st.session_state.index_data

            rag = st.session_state.rag

            # ------------------------------------------------
            # STEP 1: RETRIEVE RELEVANT SCHEMATIC PAGES
            # ------------------------------------------------

            with st.spinner(
                "Searching relevant protection and control schematics..."
            ):

                matches = rag.retrieve(
                    query=fault_description,

                    pdf_sha256=index_data["pdf_sha256"],

                    top_k=top_k
                )

            if not matches:

                st.warning(
                    "No relevant schematic pages were retrieved. "
                    "Try describing the fault using relay codes, "
                    "feeder names or alarm indications."
                )

            else:

                # ------------------------------------------------
                # STEP 2: GROQ FAULT DIAGNOSIS
                # ------------------------------------------------

                with st.spinner(
                    "Analyzing retrieved schematics and preparing "
                    "the troubleshooting report..."
                ):

                    report = diagnose_fault(
                        fault_description=fault_description,

                        matches=matches,

                        api_key=api_key,

                        reasoning_model=reasoning_model,

                        vision_model=vision_model,

                        include_images=include_images
                    )

                # ------------------------------------------------
                # STEP 3: DISPLAY REPORT
                # ------------------------------------------------

                st.divider()

                st.header(
                    "3. Fault Troubleshooting Report"
                )

                st.markdown(report)

                # ------------------------------------------------
                # STEP 4: DISPLAY MATCHING SCHEMATIC PAGES
                # ------------------------------------------------

                st.divider()

                st.header(
                    "4. Relevant Schematic Drawings"
                )

                for match in matches:

                    metadata = match["metadata"]

                    page_number = metadata["page_number"]

                    sheet_title = metadata.get(
                        "sheet_title",
                        "Unknown Sheet"
                    )

                    with st.expander(
                        f"PDF Page {page_number} - {sheet_title}",
                        expanded=True
                    ):

                        st.markdown(
                            f"""
                            **Drawing Number:** {
                                metadata.get(
                                    'drawing_number',
                                    'Not identified'
                                )
                            }

                            **Bay / Feeder:** {
                                metadata.get(
                                    'bay_or_feeder',
                                    'Not identified'
                                )
                            }

                            **Retrieval Distance:** {
                                round(match['distance'], 4)
                            }
                            """
                        )

                        image_path = Path(
                            metadata["image_path"]
                        )

                        if image_path.exists():

                            st.image(
                                str(image_path),

                                caption=(
                                    f"Original PDF Page {page_number}"
                                ),

                                use_container_width=True
                            )

                        else:

                            st.warning(
                                "Schematic page image is missing "
                                "from the local cache."
                            )

                        st.markdown(
                            "**AI-extracted Schematic Information**"
                        )

                        st.code(
                            match["document"],
                            language="text"
                        )

        except Exception as error:

            st.error(
                f"Fault diagnosis failed: {error}"
            )

            st.info(
                "Check your Groq API key, selected model, "
                "API quota and internet connection."
            )


# ============================================================
# ENGINEERING SAFETY DISCLAIMER
# ============================================================

st.divider()

st.warning(
    """
    ENGINEERING SAFETY NOTICE

    This AI assistant is intended for engineering decision support only.

    All identified relay contacts, device codes, terminal numbers,
    wire tags and circuit paths must be verified against the original
    approved protection and control drawings.

    Never use AI-generated output as the sole basis for switching,
    isolation, protection modifications, testing or return-to-service.

    All physical inspections and measurements must be carried out
    by qualified and authorized personnel under approved site safety,
    switching, isolation, LOTO and proving-dead procedures.

    Never open an energized CT secondary circuit or bypass protection
    and interlocking systems.
    """
)
