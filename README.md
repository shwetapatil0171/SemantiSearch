# SemantiSearch

**An offline-capable semantic search engine for typed and scanned PDFs, engineered with a custom C++17 K-D Tree spatial index and a Python/Flask backend.**

SemantiSearch retrieves verbatim paragraphs, intact code blocks, and exact page numbers directly from local documents—eliminating generative AI hallucinations and external API dependencies.

---

## Key Capabilities

- **Zero-Hallucination Retrieval:** Extracts exact source paragraphs, definitions, and page citations without LLM fabrication.
- **Custom C++17 Spatial Index:** Built from scratch with bounding-hyperplane branch pruning for low-latency multidimensional nearest-neighbor search.
- **Parallel Greyscale OCR:** Processes scanned PDFs via PyMuPDF (`fitz`) and Tesseract OCR with real-time page-by-page progress tracking.
- **Structure-Aware Chunking:** Preserves complete code blocks and comparison tables intact during document ingestion.
- **Definition Boosting:** Weights core concept explanations higher in search rankings for study notes and technical manuals.
- **Minimalist Search UI:** Single-card **Top Answer** interface with highlighted query keywords and toggleable **Engine Stats** (indexed vector count and microsecond query latency).

---

## System Architecture

```text
┌─────────────────────────────┐
│  Typed / Scanned PDFs & MD  │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  PyMuPDF + Parallel OCR     │  ◄── Greyscale conversion + live page progress
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Structure-Aware Chunking   │  ◄── Preserves code blocks & tables
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  TF-IDF + 64D TruncatedSVD  │  ◄── L2-normalized dense embeddings
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  C++17 K-D Tree Engine      │  ◄── Bounding-hyperplane branch pruning
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│  Flask Web UI (Port 7860)   │  ◄── Top Answer card + microsecond latency stats
└─────────────────────────────┘
```

---

## Technology Stack

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **Spatial Search Core** | C++17 (`-O3`) | Custom K-D Tree construction, hyperplane pruning, & latency benchmarking |
| **Vectorization & NLP** | `scikit-learn` | TF-IDF weighting, 64-dimensional TruncatedSVD, & L2 normalization |
| **Document & OCR Pipeline** | PyMuPDF (`fitz`), Tesseract OCR | Fast text extraction and parallel greyscale OCR for scanned pages |
| **Web Server & API** | Python, Flask, Gunicorn | Request routing, indexing orchestration, and production WSGI serving |
| **Frontend Interface** | HTML5, CSS3, JavaScript | Single-card Top Answer view, keyword highlighting, & Engine Stats toggle |
| **Deployment** | Docker (Render) | Reproducible containerized build with C++ compiler and Tesseract pre-installed |

---

## Repository Structure

```text
SemantiSearch/
├── kdtree.h            # K-D Tree node structures and class interface
├── kdtree.cpp          # Tree construction and bounding-hyperplane pruning logic
├── main.cpp            # C++17 search engine CLI entry point
├── benchmark.cpp       # Microsecond search latency benchmarking suite
├── app.py              # Flask backend, OCR pipeline, chunking, & SVD embeddings
├── templates/
│   └── index.html      # Top Answer UI and Engine Stats dashboard
├── requirements.txt    # Python dependencies
├── Dockerfile          # Multi-stage/production container setup for Render
└── README.md
```

---

## Getting Started

### Prerequisites
* **C++ Compiler:** `g++` with C++17 support
* **Python:** Version 3.9 or higher
* **Tesseract OCR:** Installed and available on your system `PATH`

### 1. Build the C++17 Search Engine
Compile the core binary with `-O3` optimizations:
```bash
g++ -std=c++17 -O3 main.cpp kdtree.cpp -o semantisearch
```
*(Optional)* Build and run the C++ performance benchmark:
```bash
g++ -std=c++17 -O3 benchmark.cpp kdtree.cpp -o benchmark && ./benchmark
```

### 2. Configure the Python Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launch the Application
Start the server on port `7860`:
```bash
python app.py
```
Access the web interface at `http://127.0.0.1:7860`.

---

## Containerized Deployment

To build and run the full stack via Docker (configured for Render):

```bash
docker build -t semantisearch .
docker run -p 7860:7860 semantisearch
```

---

## License

Distributed under the [MIT License](LICENSE).
