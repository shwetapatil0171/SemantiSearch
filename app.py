import os
import re
import subprocess
from flask import Flask, render_template, request, jsonify
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

app = Flask(__name__)
CPP_BINARY = ".\\semantisearch.exe" if os.name == "nt" else "./semantisearch"

vectorizer = None
svd = None

def rebuild_vectors():
    global vectorizer, svd
    if not os.path.exists("notes.txt"):
        with open("notes.txt", "w", encoding="utf-8") as f:
            f.write("[System] SemantiSearch knowledge base initialized.")

    with open("notes.txt", "r", encoding="utf-8") as f:
        notes = [line.strip() for line in f if line.strip()]

    clean_notes = [n.replace("~NL~", " ") for n in notes]

    # Phrase-aware vectorizer (matches 1-word and 2-word concepts like "create display")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(clean_notes)

    n_components = min(64, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
    if n_components >= 2:
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        embeddings = normalize(svd.fit_transform(tfidf_matrix))
    else:
        svd = None
        embeddings = normalize(tfidf_matrix.toarray())

    with open("vectors.txt", "w", encoding="utf-8") as f:
        for note, vec in zip(notes, embeddings):
            safe_label = note.replace(" ", "_")
            vec_str = " ".join(f"{val:.6f}" for val in vec)
            f.write(f"{safe_label} {vec_str}\n")
    return len(notes)

rebuild_vectors()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/search", methods=["POST"])
def search():
    query = request.json.get("query", "").strip()
    if not query:
        return jsonify({"error": "Empty query"})

    q_tfidf = vectorizer.transform([query])
    if svd is not None:
        q_vec = normalize(svd.transform(q_tfidf))[0]
    else:
        q_vec = normalize(q_tfidf.toarray())[0]

    with open("query.txt", "w", encoding="utf-8") as f:
        f.write(" ".join(f"{val:.6f}" for val in q_vec))

    result = subprocess.run([CPP_BINARY], capture_output=True, text=True)
    return jsonify({"output": result.stdout.strip()})

@app.route("/add_note", methods=["POST"])
def add_note():
    new_note = request.json.get("note", "").strip()
    if new_note:
        with open("notes.txt", "a", encoding="utf-8") as f:
            f.write("\n[Manual_Note] " + new_note)
        count = rebuild_vectors()
        return jsonify({"status": "added", "total": count})
    return jsonify({"error": "Empty note"})

@app.route("/upload_pdf", methods=["POST"])
def upload_pdf():
    if "pdf_file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["pdf_file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Please upload a valid .pdf file"}), 400

    clean_filename = file.filename.replace(" ", "_")
    reader = PdfReader(file)

    # Combine pages continuously so code spanning two pages stays in one chunk
    all_lines = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text:
            continue
        all_lines.append(f"--- [Page {page_num}] ---")
        lines = [re.sub(r' +', ' ', l).strip() for l in text.splitlines() if l.strip()]
        all_lines.extend(lines)

    formatted_text = "~NL~".join(all_lines)
    chunks = []

    # 1600-character window with 400-character overlap keeps complete code programs intact
    chunk_size = 1600
    overlap = 400
    for i in range(0, len(formatted_text), chunk_size - overlap):
        chunk = formatted_text[i:i + chunk_size].strip()
        if len(chunk) > 40:
            chunks.append(f"[{clean_filename}]~NL~{chunk}")

    if not chunks:
        return jsonify({"error": "No readable text found in PDF"}), 400

    with open("notes.txt", "a", encoding="utf-8") as f:
        for chunk in chunks:
            f.write("\n" + chunk)

    total_count = rebuild_vectors()
    return jsonify({"added_chunks": len(chunks), "total": total_count})

@app.route("/clear", methods=["POST"])
def clear_notes():
    with open("notes.txt", "w", encoding="utf-8") as f:
        f.write("[System] SemantiSearch knowledge base initialized.")
    total_count = rebuild_vectors()
    return jsonify({"total": total_count})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)

