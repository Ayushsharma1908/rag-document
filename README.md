# Document Q&A RAG System

> An end-to-end Retrieval-Augmented Generation (RAG) web application built with Flask, local sentence embeddings, a custom `numpy` vector store, and the Google Gemini API.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Flask](https://img.shields.io/badge/Flask-3.0.3-lightgrey)
![Gemini](https://img.shields.io/badge/Google_Gemini-3.5_Flash-orange)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-all--MiniLM--L6--v2-green)

Instead of relying on an external vector database like Pinecone or ChromaDB, this project implements a **custom, math-driven vector store** backed by `pickle` and pure `numpy` cosine similarity. It demonstrates every stage of a RAG pipeline—document parsing, chunking, local embedding generation, vector retrieval, and grounded LLM generation—with minimal dependencies.

---

## Features

- **PDF Ingestion & Sliding-Window Chunking**: Extracts text from uploaded PDFs with `PyPDF2` and splits it into overlapping 300-word chunks (50-word overlap) to preserve context across chunk boundaries.
- **Local Embeddings**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to encode chunks and queries locally into 384-dimensional vectors without external embedding API calls.
- **Custom Vector Search**: Computes cosine similarity directly with `numpy` to retrieve the top 3 most relevant chunks from `vector_store.pkl`.
- **Grounded Answer Generation**: Sends the retrieved context and question to the Google Gemini API (`gemini-3.5-flash`) with a strict prompt instructing the model to answer only from the provided context.
- **Source Citations**: Displays the exact source filename and chunk index for every chunk used to generate an answer.
- **Model Inspection Utility**: Includes `test_models.py` to verify your `GEMINI_API_KEY` and list available Gemini models.

---

## Tech Stack

- **Backend**: Python, Flask (`3.0.3`)
- **PDF Parsing**: `PyPDF2` (`3.0.1`)
- **Embeddings**: `sentence-transformers` (`2.7.0`, model: `all-MiniLM-L6-v2`)
- **Vector Math & Storage**: `numpy`, Python `pickle` (`vector_store.pkl`)
- **LLM Generation**: Google Gemini REST API (`gemini-3.5-flash` via `requests`)
- **Frontend**: HTML, CSS, and vanilla JavaScript (`templates/index.html`)

---

## Project Structure

```text
rag-document-qa/
├── app.py                # Flask app, ingestion/query routes, vector search & Gemini call
├── ingest.py             # Standalone PDF extraction and chunking helper functions
├── test_models.py        # Helper script to list available Gemini models for your API key
├── requirements.txt      # Pinned Python dependencies
├── templates/
│   └── index.html        # Web UI for uploading PDFs and asking questions
└── README.md
```

> At runtime, uploaded PDFs are stored in `uploads/` and indexed chunks/embeddings are persisted to `vector_store.pkl`.

---

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd rag-document-qa
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Set your Gemini API key

Get an API key from Google AI Studio and set it as an environment variable:

```powershell
# Windows (PowerShell)
$env:GEMINI_API_KEY="your_google_ai_studio_key"
```

```bash
# macOS / Linux
export GEMINI_API_KEY="your_google_ai_studio_key"
```

*(Optional)* Verify your API key and inspect available models:

```bash
python test_models.py
```

### 4. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000/` in your browser, upload a PDF document, wait for ingestion to complete, and start asking questions.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the web interface (`templates/index.html`). |
| `GET` | `/health` | Returns `{"status": "healthy"}` (`200 OK`). |
| `POST` | `/ingest` | Accepts a `multipart/form-data` PDF under the `file` field, chunks and embeds it, and saves it to `vector_store.pkl`. |
| `POST` | `/query` | Accepts JSON `{"question": "..."}` and returns `{"answer": "...", "sources": [...]}` using the top 3 matching chunks. |

---

## How It Works (Under the Hood)

1. **Parse**: `PyPDF2.PdfReader` extracts text page by page from the uploaded PDF.
2. **Chunk**: `chunk_text` splits the extracted words into 300-word segments with a 50-word sliding overlap so sentences and concepts are not cut abruptly at boundaries.
3. **Embed**: `SentenceTransformer('all-MiniLM-L6-v2')` encodes each chunk locally into a 384-dimensional vector.
4. **Store**: Chunks, embeddings, and source metadata (`source`, `chunk_index`) are persisted locally in `vector_store.pkl`.
5. **Retrieve**: Incoming questions are embedded with the same model, and `numpy` computes cosine similarity against all stored vectors to select the top 3 chunks (`k = 3`).
6. **Generate**: The top 3 chunks are combined into a grounded prompt and sent to `gemini-3.5-flash` via the Google Generative Language API. If the answer is not present in the retrieved context, the model is instructed to respond that it does not know based on the provided documents.

---

## Notes & Limitations

- Only PDFs with selectable/extractable text are supported (scanned image-only PDFs are not OCR'd).
- `vector_store.pkl` is loaded into memory on each `/ingest` and `/query` request, making this design best suited for small-to-medium document collections.
