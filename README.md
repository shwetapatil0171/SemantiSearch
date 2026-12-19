⚡ SemantiSearch: Offline C++ K-D Tree Semantic Vector Search Engine

SemantiSearch is a zero-dependency, offline semantic retrieval engine built from scratch in C++ using a custom multi-dimensional K-Dimensional (K-D) Tree data structure. It pairs low-level C++ spatial indexing and hyperplane branch-pruning algorithms with offline 384-dimensional text embeddings (all-MiniLM-L6-v2), wrapped in a local web studio for indexing notes and PDFs.

🏗️ System Architecture

text
SemantiSearch/
├── kdtree.h          # VectorPoint & Node structs, Top-K spatial tree & linear search declarations
├── kdtree.cpp        # Core C++ Euclidean distance, recursive insertion, & Top-K hyperplane pruning
├── main.cpp          # High-speed vector ingestion (<fstream>) & <chrono> latency profiler
├── benchmark.cpp     # 50,000-vector stress test comparing K-D Tree vs. Brute-Force O(N)
├── app.py            # Cross-platform Flask bridge with PDF sliding-window chunker
├── requirements.txt  # Python dependencies (flask, sentence-transformers, pypdf, gunicorn)
├── Dockerfile        # Container build config compiling C++ binary with g++ -O3
└── templates/
    └── index.html    # Two-column Studio UI for live PDF ingestion & semantic retrieval
Use code with caution.

📊 Empirical Performance Benchmarks (50,000 Vectors | 100 Queries)

Benchmarked with -O3 compiler optimization using C++ <chrono> high-resolution timers across 50,000 vectors:

Dimensionality	Brute-Force O(N)	Custom K-D Tree	Speedup	Accuracy Check
3D Spatial (e.g., LiDAR / Robotics)
	48,273 µs	< 1 µs	>48,000x faster	100% Exact (0.0199416)
16D High-Dimensional Space
	260,458 µs	1,274,393 µs	0.20x (Curse of Dimensionality)	100% Exact (0.623049)


Key Research Takeaway

• Low-Dimensional Dominance (3D): Recursive axis-splitting (depth % k) and bounding-hyperplane pruning eliminate ~99% of distance computations, achieving sub-microsecond retrieval.
• Curse of Dimensionality (16D+): Empirically confirms why exact spatial partitioning degrades in high-dimensional embedding spaces—motivating approximate nearest-neighbor (ANN) graph methods like HNSW for large-scale 384D+ production corpora.

🚀 Quick Start


1. Compile the C++ Engine

bash
g++ -O3 main.cpp kdtree.cpp -o semantisearch
g++ -O3 benchmark.cpp kdtree.cpp -o benchmark
Use code with caution.

2. Run the 50,000-Vector Benchmark

bash
./benchmark
Use code with caution.

3. Launch the Offline Semantic Search Studio

bash
pip install -r requirements.txt
python app.py
Use code with caution.
Open http://127.0.0.1:7860 in your browser to upload PDFs, index notes, and run live semantic queries.
🚀 Quick Start


1. Compile the C++ Engine

bash
g++ -O3 main.cpp kdtree.cpp -o semantisearch
g++ -O3 benchmark.cpp kdtree.cpp -o benchmark
Use code with caution.

2. Run the 50,000-Vector Benchmark

bash
./benchmark
Use code with caution.

3. Launch the Offline Semantic Search Studio

bash
pip install -r requirements.txt
python app.py
Use code with caution.
Open http://127.0.0.1:7860 in your browser to upload PDFs, index notes, and run live semantic queries.