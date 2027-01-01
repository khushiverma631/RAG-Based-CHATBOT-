# AskMyDoc — Document Intelligence & Hybrid RAG Assistant

AskMyDoc is a local-first, CPU-friendly Retrieval-Augmented Generation (RAG) web application for uploading, managing, and querying multiple PDF documents with grounded citations and page-level traceability.

---

## Key Features

- **Multi-PDF Workspace Management**: Upload up to 10 PDFs at once, persist document metadata across restarts, delete individual PDFs (rebuilding the index cleanly), or clear the workspace.
- **Reliable PDF Ingestion**: Page-by-page extraction with PyMuPDF (`pymupdf`), text normalization, empty/corrupted/scanned-PDF validation, and sentence/paragraph-aware chunking (`chunk_size=800`, `overlap=100`).
- **Hybrid Retrieval (Dense + Sparse + RRF)**:
  - **Semantic Search**: `all-MiniLM-L6-v2` normalized embeddings + `FAISS IndexFlatIP` (cosine similarity).
  - **Keyword Search**: Pure-Python BM25 index (`BM25Index`) for exact technical terms, acronyms, and identifiers.
  - **Fusion**: Reciprocal Rank Fusion (RRF) with normalized scores.
- **Grounded Generation & Citations**: Groq-hosted LLM (`ChatGroq`) instructed to answer strictly from retrieved passages, cite source filenames and page numbers, and refuse out-of-scope questions rather than hallucinating.
- **Automated Evaluation**: Built-in evaluation script (`tests/evaluate_rag.py`) measuring Hit Rate@K, MRR@K, keyword recall, refusal accuracy, and latency.

---

## Models Used

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU-friendly)
- **Vector & Keyword Search**: `FAISS IndexFlatIP` + `BM25Index` (fused with RRF)
- **LLM**: `openai/gpt-oss-20b` via Groq API (`ChatGroq`)

---

## How It Works (Architecture)

**1. Document Indexing (when you upload PDFs)**
```text
Upload PDFs ──▶ Extract Text (PyMuPDF) ──▶ Split into Chunks (800 chars) ──▶ Build Search Index (FAISS + BM25)
```

**2. Question Answering (when you ask a question)**
```text
User Question ──▶ Hybrid Search (Top 6 chunks) ──▶ Send Chunks + Question to Groq LLM ──▶ Cited Answer + Page Sources
```

---

## Measured Evaluation Results

Evaluated on 5 ML/RAG research papers (`587` chunks, `top_k=6`, CPU retrieval + Groq `openai/gpt-oss-20b`):

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Hit Rate @ 6** | **1.00 (100%)** | Correct PDF & page retrieved in top 6 for all answerable queries |
| **MRR @ 6** | **0.7667** | Strong top-3 ranking across 587 overlapping chunks |
| **Refusal Accuracy** | **1.00 (100%)** | Zero hallucinations on out-of-scope questions |
| **Avg Keyword Recall** | **0.65 (65%)** | Expected technical terms present in generated answers |
| **Index Build Time (CPU)** | **41.0 s** | One-time PyMuPDF + MiniLM embedding for 587 chunks |
| **Avg Retrieval Latency** | **17.7 ms** | Hybrid FAISS + BM25 + RRF on CPU |
| **Avg LLM Latency** | **3,222.3 ms** | Groq API generation (99.4% of end-to-end latency) |

---

## Project Structure

```text
AskMyDoc/
├── src/
│   ├── app.py            # Flask server, API routes, workspace state, LLM prompting
│   ├── ingest.py         # PDF validation, page extraction, cleaning, chunking
│   └── retriever.py      # Hybrid FAISS + BM25 + RRF retriever
├── templates/
│   └── index.html        # Chat & document management UI
├── static/
│   └── style.css         # Application styling
├── tests/
│   ├── eval_dataset.json # Grounded Q&A + refusal benchmark
│   └── evaluate_rag.py   # Retrieval & generation evaluation runner
├── papers/               # Sample research PDFs
├── requirements.txt
└── README.md
```

---

## Setup & Usage

1. **Create environment & install dependencies**
   ```bash
   conda create -n askmydoc python=3.11 -y
   conda activate askmydoc
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   Create a `.env` file in the project root:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Run the application**
   ```bash
   python src/app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

4. **Run RAG evaluation**
   ```bash
   python tests/evaluate_rag.py
   ```

---

## Future Scope

- **Cross-Encoder Reranking (GPU)**: Retrieve top 20–30 candidates via Hybrid Search and rerank down to top 5–6 when scaling to 100+ PDFs on GPU.
- **Incremental Per-Document Indexing**: Cache embeddings per `document_id` in persistent storage (Qdrant / pgvector / disk-backed FAISS) to avoid full rebuilds on upload/delete.
- **Streaming Responses**: Server-Sent Events (SSE) for real-time token streaming.
- **OCR Support**: Fallback OCR for scanned PDFs.