
import os
import hashlib
import streamlit as st
from dotenv import load_dotenv
import fitz

import ingestion
import rag_engine as rag


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

st.set_page_config(
    page_title="Grid Station Protection & Control Fault Assistant",
    page_icon="⚡",
    layout="wide"
)

MAX_PAGES = int(os.getenv("MAX_PAGES", "300"))

DEFAULT_TOP_K = 5

st.title("⚡ Grid Station Protection & Control Fault Troubleshooting Assistant")

st.markdown(
    """
    Upload a protection and control schematic PDF, describe the fault,
    and use the assistant to identify possible causes and relevant
    schematic locations.
    """
)

# ============================================================
# SESSION STATE
# ============================================================

if "index_data" not in st.session_state:
    st.session_state.index_data = None

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "uploaded_pdf_name" not in st.session_state:
    st.session_state.uploaded_pdf_name = None

if "fault_description" not in st.session_state:
    st.session_state.fault_description = ""

if "diagnosis_result" not in st.session_state:
    st.session_state.diagnosis_result = None


# ============================================================
# SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.header("Settings")

    api_key = os.getenv("GROQ_API_KEY", "")

    if not api_key:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Enter your Groq API key."
        )

    vision_model = os.getenv(
        "VISION_MODEL",
        "qwen/qwen3.8-27b"
    )

    reasoning_model = os.getenv(
        "REASONING_MODEL",
        "openai/gpt-oss-120b"
    )

    top_k = st.slider(
        "Number of relevant schematic pages",
        min_value=1,
        max_value=15,
        value=DEFAULT_TOP_K
    )

    include_images = st.checkbox(
        "Include schematic page images in diagnosis",
        value=True
    )

    st.divider()

    st.subheader("PDF Processing")

    st.write(f"Maximum pages: **{MAX_PAGES}**")

    st.caption(
        "Pages are processed sequentially to reduce API rate-limit problems."
    )


# ============================================================
# PDF UPLOAD
# ============================================================

st.header("1. Upload Schematic PDF")

uploaded_file = st.file_uploader(
    "Upload scanned or image-based protection and control schematic PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

    st.info(f"Selected file: {uploaded_file.name}")

    if st.session_state.pdf_hash != pdf_hash:

        st.session_state.index_data = None
        st.session_state.pdf_hash = pdf_hash
        st.session_state.uploaded_pdf_name = uploaded_file.name
        st.session_state.diagnosis_result = None

    try:
        pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pdf_pages = len(pdf_document)
        pdf_document.close()

        pages_to_process = min(total_pdf_pages, MAX_PAGES)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total PDF Pages", total_pdf_pages)
        col2.metric("Pages to Process", pages_to_process)
        col3.metric("Maximum Allowed", MAX_PAGES)

        if total_pdf_pages > MAX_PAGES:
            st.warning(
                f"This PDF contains {total_pdf_pages} pages. "
                f"Only the first {MAX_PAGES} pages will be processed."
            )

    except Exception as e:
        st.error(f"Unable to read PDF: {e}")
        st.stop()

    if st.button(
        "Process PDF and Build Knowledge Base",
        type="primary",
        use_container_width=True
    ):

        if not api_key:
            st.error("Please provide your Groq API key in the sidebar.")

        else:

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:

                status_text.info(
                    f"Starting processing of {pages_to_process} pages..."
                )

                # The ingestion module must support a page limit of 300.
                index_data = ingestion.ingest_pdf(
                    pdf_bytes=pdf_bytes,
                    pdf_name=uploaded_file.name,
                    api_key=api_key,
                    vision_model=vision_model,
                    max_pages=MAX_PAGES
                )

                st.session_state.index_data = index_data
                st.session_state.pdf_hash = pdf_hash
                st.session_state.uploaded_pdf_name = uploaded_file.name

                progress_bar.progress(100)

                status_text.success(
                    "PDF processing and knowledge-base creation completed."
                )

                st.session_state.diagnosis_result = None

                st.rerun()

            except TypeError as e:

                st.error(
                    "Your ingestion.py does not yet support the max_pages "
                    "argument. Update ingestion.py to accept max_pages=300."
                )

                st.exception(e)

            except Exception as e:

                st.error("PDF processing failed.")

                st.exception(e)


# ============================================================
# INDEX STATUS
# ============================================================

st.divider()

st.header("2. Knowledge Base Status")

if st.session_state.index_data:

    st.success("Schematic knowledge base is ready.")

    st.write(
        f"**PDF:** {st.session_state.uploaded_pdf_name}"
    )

    st.write(
        f"**PDF SHA-256:** `{st.session_state.pdf_hash}`"
    )

    st.write(
        f"**Indexed information:** {len(st.session_state.index_data)} records"
        if hasattr(st.session_state.index_data, "__len__")
        else "Indexed information is available."
    )

else:

    st.warning(
        "No schematic has been indexed yet. Upload a PDF and process it "
        "before requesting a diagnosis."
    )


# ============================================================
# FAULT DESCRIPTION
# ============================================================

st.divider()

st.header("3. Describe the Fault")

st.markdown(
    """
    Enter the observed fault, relay indication, alarm, trip condition,
    or abnormal equipment behavior.
    """
)

with st.form("fault_diagnosis_form"):

    fault_description = st.text_area(
        "Fault Description",
        value=st.session_state.fault_description,
        height=180,
        placeholder=(
            "Example:\n"
            "220 kV Line-1 tripped on distance protection.\n"
            "Relay indication: Zone-1 operated.\n"
            "Breaker opened successfully.\n"
            "Please identify the possible causes and relevant "
            "protection circuit locations from the uploaded schematic."
        ),
        key="fault_input"
    )

    submit_diagnosis = st.form_submit_button(
        "Analyze Fault",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.index_data is None
    )


# ============================================================
# FAULT DIAGNOSIS
# ============================================================

if submit_diagnosis:

    if not fault_description.strip():

        st.error("Please enter a fault description.")

    elif not api_key:

        st.error("Please provide your Groq API key.")

    elif not st.session_state.index_data:

        st.error("Please process a schematic PDF first.")

    else:

        st.session_state.fault_description = fault_description

        with st.spinner(
            "Searching schematic knowledge base and analyzing fault..."
        ):

            try:

                # Retrieve relevant schematic records.
                matches = rag.retrieve(
                    query=fault_description,
                    pdf_sha256=st.session_state.pdf_hash,
                    top_k=top_k
                )

                if not matches:

                    st.warning(
                        "No relevant schematic information was retrieved. "
                        "Try describing the fault using relay names, "
                        "ANSI codes, bay names, or terminal numbers."
                    )

                else:

                    result = rag.diagnose_fault(
                        fault_description=fault_description,
                        matches=matches,
                        api_key=api_key,
                        reasoning_model=reasoning_model,
                        vision_model=vision_model,
                        include_images=include_images
                    )

                    st.session_state.diagnosis_result = {
                        "result": result,
                        "matches": matches
                    }

            except Exception as e:

                st.error("Fault analysis failed.")

                st.exception(e)


# ============================================================
# DISPLAY DIAGNOSIS
# ============================================================

if st.session_state.diagnosis_result:

    diagnosis = st.session_state.diagnosis_result

    st.divider()

    st.header("4. Fault Analysis Report")

    st.markdown(diagnosis["result"])

    st.divider()

    st.header("5. Relevant Schematic References")

    matches = diagnosis["matches"]

    for i, match in enumerate(matches, start=1):

        metadata = match.get("metadata", {})
        content = match.get("content", "")

        page_number = metadata.get(
            "page_number",
            metadata.get("page", "Unknown")
        )

        sheet_title = metadata.get(
            "sheet_title",
            "Not identified"
        )

        drawing_number = metadata.get(
            "drawing_number",
            "Not identified"
        )

        with st.expander(
            f"Reference {i} | PDF Page {page_number} | {sheet_title}",
            expanded=(i == 1)
        ):

            col1, col2 = st.columns(2)

            with col1:
                st.write(f"**Drawing Number:** {drawing_number}")

            with col2:
                st.write(f"**PDF Page:** {page_number}")

            st.markdown("**Extracted schematic information:**")

            st.write(content)

            image_path = metadata.get("image_path")

            if image_path and os.path.exists(image_path):

                st.image(
                    image_path,
                    caption=f"Schematic PDF Page {page_number}",
                    use_container_width=True
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    """
    Engineering decision-support tool only. Always verify the suggested
    fault causes against the original approved drawings, relay event records,
    protection settings, and site safety procedures before taking action.
    """
)
