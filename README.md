
# Grid Station Protection & Control Fault Troubleshooting RAG Assistant

A Streamlit application that turns scanned/image-based protection and control schematic
PDFs into a searchable local knowledge base, then uses Groq to draft an evidence-grounded
troubleshooting report.

## Features

- Renders every PDF page to PNG using PyMuPDF (default 220 DPI).
- Sends pages sequentially to a Groq vision model for structured schematic reading.
- Retries HTTP 429 and transient 5xx responses with exponential backoff.
- Caches page descriptions and rendered images by the PDF SHA-256 hash.
- Uses local Sentence Transformers embeddings and persistent ChromaDB; no paid embedding API.
- Retrieves relevant sheets for a fault description and produces a structured report.
- Shows the matching page previews and indexed observations in the Streamlit UI.
- Optional visual cross-check sends no more than three retrieved page images in a diagnosis request.

## Important model availability note

Groq model names and access can change. The requested defaults
`qwen/qwen3.8-27b` and `openai/gpt-oss-120b` are configurable, but a model may not
be enabled for your account or may not support image input. If Groq returns
`model_not_found`, `unsupported image`, or a deprecation error, replace the model
name in the sidebar or `.env` with a currently available model. Use a vision-capable
model for ingestion and optional image cross-check. A text-only model can be used
for the reasoning pass when `Send up to 3 matching page images` is disabled.

Check the current Groq model catalogue and API documentation:
- https://console.groq.com/docs/models
- https://console.groq.com/docs/vision

## 1. Requirements

- Python 3.10 or newer (3.11 recommended)
- A Groq account and API key: https://console.groq.com/keys
- Internet connection for Groq requests and first-time embedding model download
- Local disk space for rendered pages, ChromaDB, and the embedding model

## 2. Install

### Windows (PowerShell)

```powershell
cd grid_station_rag_assistant
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

### Linux / macOS

```bash
cd grid_station_rag_assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Configure Groq

Copy `.env.example` to `.env` and add your key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_VISION_MODEL=qwen/qwen3.8-27b
GROQ_REASONING_MODEL=openai/gpt-oss-120b
```

Never commit `.env` or share your API key. You can alternatively paste the key
into the password field in the Streamlit sidebar.

Confirm that the chosen vision model is available to your account and accepts image
inputs. Model names in this project are environment-configurable, not guaranteed
to remain available indefinitely.

## 4. Run

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (normally http://localhost:8501).

## 5. Use

1. Enter your Groq API key in the sidebar (or configure `.env`).
2. Upload the scanned schematic PDF.
3. Click **Render and index schematic**. Pages are rendered and processed sequentially.
4. Wait for the local embedding model to load and ChromaDB to index the page descriptions.
5. Enter the fault symptom and click **Retrieve schematics and generate troubleshooting report**.
6. Review the report and open the retrieved page previews. Verify every reference on the original approved drawing.

Re-uploading the same PDF in the same project directory reuses the local vision-index
cache when its rendered page images are still present. Cache files are stored under
`cache/<pdf-sha256>/`. Do not delete this folder if you want to preserve the cache.

## 6. Free-tier and performance tuning

The default delay is 2 seconds between page requests. Increase it if your account
hits rate limits. Retry delay uses exponential backoff and honors `Retry-After` when
provided. A long drawing set can still exceed free-tier daily/token limits; process
smaller PDF batches if necessary.

Environment options:

| Variable | Default | Purpose |
|---|---:|---|
| `GROQ_REQUEST_DELAY_SECONDS` | `2.0` | Delay between page requests |
| `GROQ_MAX_RETRIES` | `6` | Retry count for 429 / 5xx |
| `GROQ_BACKOFF_BASE_SECONDS` | `2.0` | Exponential backoff base |
| `RENDER_DPI` | `220` | PDF rendering resolution |
| `MAX_IMAGE_EDGE` | `1800` | Maximum vision image edge in pixels |
| `JPEG_QUALITY` | `82` | JPEG compression quality |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local sentence-transformer |
| `TOP_K` | `4` | Number of pages retrieved |

## 7. Data and privacy

- PDF pages, index JSON, and ChromaDB vectors remain in the local `cache/` directory.
- The rendered page image is sent to Groq during vision indexing.
- If optional visual cross-check is enabled, up to three retrieved page images are sent
  to Groq again during diagnosis.
- The fault description and retrieved text are sent to Groq for diagnosis.
- Do not upload classified, restricted, customer-confidential, or otherwise sensitive
  grid drawings unless your organization's information-security policy permits it.
- Back up `cache/` if you need to preserve the local index.

## 8. Engineering limitations and safe use

This is a decision-support prototype, not a protection engineering design verifier,
relay setting tool, or switching instruction system. Vision models can misread
low-resolution scans, symbols, contact states, wire crossings, and terminal labels.
A retrieved page may be relevant by text similarity but still not contain the exact
circuit required for the fault.

- Verify every cited page, device, terminal, and wire tag against the original approved
  as-built drawing and current site records.
- Do not treat model-generated likelihoods as statistical probabilities.
- The assistant must not be used as the sole basis for operation, isolation, testing,
  protection changes, or return-to-service.
- Only qualified and authorized personnel may perform checks under approved site
  procedures, permits, switching, LOTO, and proving-dead requirements.
- Never open an energized CT secondary circuit. Never bypass interlocks or protection.

## 9. Troubleshooting

**`model_not_found`**: Select a currently available model in the sidebar and confirm
your Groq account has access.

**Vision/image input error**: The selected model is not vision-capable or the image
payload is too large. Select a supported vision model, reduce `MAX_IMAGE_EDGE`, or
lower JPEG quality.

**429 rate limit**: Increase request delay, process fewer pages per batch, and allow
the exponential retry logic to complete. Free-tier limits are controlled by Groq and
can change.

**Slow first launch**: Sentence Transformers downloads the embedding model once.
Subsequent launches use the local model cache.

**ChromaDB / package install issue**: Use a clean Python 3.11 virtual environment and
reinstall `requirements.txt`.

**No relevant pages retrieved**: Confirm indexing completed, try a more descriptive
fault query, or increase top-k. The retriever searches only the currently indexed PDF.
