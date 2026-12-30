# SemantiSearch — Semantic PDF & Study Notes Search Engine

**Live Demo:** https://semantisearch.onrender.com

SemantiSearch is a lightweight semantic search engine built to help students quickly locate definitions, formulas, tables, and code snippets across 150+ page digital and scanned lecture PDFs during exam preparation.

---

## Key Features
- **Search by Meaning, Not Just Exact Keywords:** Converts document chunks into L2-normalized TF-IDF + 64-dimensional `TruncatedSVD` vectors and retrieves top matches using a custom **C++17 K-D Tree**.
- **Hybrid PDF & OCR Ingestion:**
  - **Typed PDFs:** Extracted server-side via **PyMuPDF** with coordinate-aware row grouping to preserve tables, code blocks, and mathematical equations.
  - **Scanned / Handwritten PDFs:** Rendered and OCR-processed directly on the client device via **PDF.js** and **Tesseract.js (WebAssembly)** in 10-page batches to avoid server memory limits on free-tier hosting.
- **Typo & Query Normalization:** Includes domain-specific term normalization and fuzzy vocabulary matching (`difflib`) to handle spelling mistakes in technical queries.
- **Cross-Platform Progressive Web App (PWA):** Installable on Android, Windows, and macOS, with Android **Web Share Target** support (`Share → SemantiSearch` from WhatsApp, Telegram, or Files).

---

## Architecture Overview

    [ PDF / Notes Input ]
            │
            ├── Typed PDF ──────────► Flask + PyMuPDF (Coordinate Row/Table Extraction)
            └── Scanned PDF ────────► Browser PDF.js + Tesseract.js (Client-Side OCR)
                                            │
                                            ▼
                            TF-IDF + 64D TruncatedSVD (L2-Normalized)
                                            │
                                            ▼
                         C++17 K-D Tree Nearest-Neighbor Engine (main.cpp)
                                            │
                                            ▼
                        Structured UI (Tables, Code Snippets & Page Citations)

---

## Tech Stack
- **Core Search Engine:** C++17 (`kdtree.h`, `kdtree.cpp`, `main.cpp`)
- **Backend & NLP Pipeline:** Python 3.11, Flask, Scikit-learn, PyMuPDF (`fitz`), Pillow
- **Frontend & PWA:** Vanilla HTML/CSS/JS, PDF.js, Tesseract.js, Service Worker (`sw.js`)
- **Deployment:** Docker + Gunicorn on Render

---

## Local Setup & Running

### 1. Compile the C++ K-D Tree Engine
    g++ -O3 main.cpp kdtree.cpp -o semantisearch

*(On Windows, compile to `semantisearch.exe`: `g++ -O3 main.cpp kdtree.cpp -o semantisearch.exe`)*

### 2. Install Python Dependencies & Run
    pip install -r requirements.txt
    python app.py

Open `http://localhost:7860` in your browser.

---

## Why C++ K-D Tree + L2 Normalization?
Because all document and query vectors are L2-normalized (`||v|| = 1`), Euclidean distance and Cosine Similarity are directly related (`cos(θ) = 1 - d² / 2`). Compressing sparse TF-IDF vectors into 64 dense SVD components allows the custom C++ K-D Tree to perform fast nearest-neighbor retrieval in microseconds with minimal memory overhead.
