# SemantiSearch

An offline semantic search engine built in C++17 using a custom K-Dimensional (K-D) Tree paired with a lightweight Python/Flask web interface for searching typed and scanned PDFs or notes by meaning.

## Key Features

* **Custom C++17 Spatial Engine:** Implements recursive axis-splitting and bounding-hyperplane branch pruning from scratch (`kdtree.h`, `kdtree.cpp`, `main.cpp`).
* **Offline Semantic Embeddings:** Converts notes and PDF sections into normalized 64-dimensional vectors using TF-IDF + TruncatedSVD (`scikit-learn`), requiring zero external APIs or GPUs.
* **Typed, Scanned & Tabular PDF Support:** Extracts digital text and structured comparison tables via PyMuPDF (`fitz`), and runs parallel greyscale Tesseract OCR with live page-by-page progress tracking on scanned or handwritten documents.
* **Topic-Aware Chunking & Smart Ranking:** Preserves complete C/Python code blocks and tables intact, strips repetitive headers/footers, boosts definitions for `"What is..."` queries, and prioritizes explanations over exam question lists.
* **Clean, Distraction-Free Interface:** Top-first search bar, readable Calibri typography with keyword highlighting, expandable related matches, and a toggleable **Engine Stats** view showing C++ vector count and microsecond retrieval latency.
* **Saved Document Library:** Persists uploaded PDFs and indexed notes locally (or on `/data` persistent storage), allowing direct PDF viewing and single-file removal.

## Project Structure

* `kdtree.h` / `kdtree.cpp` — Core C++ K-D Tree spatial indexing, Euclidean distance, and Top-K pruning logic.
* `main.cpp` — CLI retrieval binary (`semantisearch`) that reads `vectors.txt` and `query.txt` and outputs JSON matches with microsecond timing.
* `benchmark.cpp` — Stress-test suite comparing K-D Tree retrieval against brute-force linear search across 50,000 vectors.
* `app.py` — Flask server handling PDF/table extraction, parallel OCR, topic chunking, vectorization, and C++ subprocess execution.
* `templates/index.html` — Responsive web UI for semantic search and document management.
* `Dockerfile` — Container build setup compiling C++ binaries with `-O3` and serving Flask via Gunicorn.

## Quick Start

### 1. Compile the C++ Engine
```bash
g++ -O3 main.cpp kdtree.cpp -o semantisearch
g++ -O3 benchmark.cpp kdtree.cpp -o benchmark
