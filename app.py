import os
import re
import json
import subprocess
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

app = Flask(__name__)
CPP_BINARY = ".\\semantisearch.exe" if os.name == "nt" else "./semantisearch"

vectorizer = None
svd = None

def normalize_words(text):
    text = text.lower().replace("~nl~", " ").replace("~sp~", " ")
    return re.sub(r'(ing|ed|es|e|s)\b', '', text)

def rebuild_vectors():
    global vectorizer, svd
    if not os.path.exists("notes.txt"):
        with open("notes.txt", "w", encoding="utf-8") as f:
            f.write("[System_Guide]~NL~Welcome to SemantiSearch! Upload a PDF or load the Sample DSA Notes to test instant retrieval.")

    with open("notes.txt", "r", encoding="utf-8") as f:
        notes = [line.strip() for line in f if line.strip()]

    clean_notes = [normalize_words(n) for n in notes]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=3000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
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
            safe_label = note.replace(" ", "~SP~")
            vec_str = " ".join(f"{val:.6f}" for val in vec)
            f.write(f"{safe_label} {vec_str}\n")
    return len(notes)

def get_indexed_sources():
    if not os.path.exists("notes.txt"):
        return []
    sources = {}
    with open("notes.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("[") and "]" in line:
                tag = line[1:line.index("]")]
                sources[tag] = sources.get(tag, 0) + 1
    return [{"name": k, "chunks": v} for k, v in sources.items()]

def clean_pdf_lines(raw_lines):
    noise_patterns = [
        r'^Applied Physics\s*\(.*\)$',
        r'^F\.Y\.B\.Tech\..*Page No\.\s*\d+.*$',
        r'^Page\s*\d+(\s*of\s*\d+)?$',
        r'^[\[\]⎡⎢⎣⎤⎥⎦\(\)\s]+$'
    ]
    filtered = []
    for line in raw_lines:
        s = re.sub(r'\s+', ' ', line).strip()
        if not s:
            continue
        if any(re.match(pat, s, re.IGNORECASE) for pat in noise_patterns):
            continue
        filtered.append(s)

    merged = []
    for line in filtered:
        if not merged:
            merged.append(line)
            continue

        prev = merged[-1]
        is_heading = bool(re.match(r'^(\d+(\.\d+)*[:\.\)]\s+|[A-Z][A-Za-z\s\(\)\-\/]{2,55}:)$', line))
        is_bullet = bool(re.match(r'^([•\-\*▪➢]|\d+[\.\)])\s+', line))
        is_page_tag = line.startswith("--- [Page ")
        prev_is_page_tag = prev.startswith("--- [Page ")
        prev_ends_sentence = bool(re.search(r'[.!?:]$', prev))

        if is_heading or is_bullet or is_page_tag or prev_is_page_tag or prev_ends_sentence or len(line) <= 12:
            merged.append(line)
        else:
            merged[-1] = prev + " " + line

    return merged

rebuild_vectors()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/sources", methods=["GET"])
def sources():
    return jsonify({"sources": get_indexed_sources()})

@app.route("/search", methods=["POST"])
def search():
    query = request.json.get("query", "").strip()
    if not query:
        return jsonify({"error": "Empty query"})

    clean_query = normalize_words(query)
    q_tfidf = vectorizer.transform([clean_query])
    if svd is not None:
        q_vec = normalize(svd.transform(q_tfidf))[0]
    else:
        q_vec = normalize(q_tfidf.toarray())[0]

    with open("query.txt", "w", encoding="utf-8") as f:
        f.write(" ".join(f"{val:.6f}" for val in q_vec))

    result = subprocess.run([CPP_BINARY], capture_output=True, text=True)
    try:
        parsed = json.loads(result.stdout.strip())
        return jsonify(parsed)
    except Exception:
        return jsonify({"error": "Engine parse error", "raw": result.stdout})

@app.route("/add_note", methods=["POST"])
def add_note():
    new_note = request.json.get("note", "").strip()
    if new_note:
        formatted = new_note.replace("\n", "~NL~")
        with open("notes.txt", "a", encoding="utf-8") as f:
            f.write("\n[Manual_Note]~NL~" + formatted)
        count = rebuild_vectors()
        return jsonify({"status": "added", "total": count, "sources": get_indexed_sources()})
    return jsonify({"error": "Empty note"})

@app.route("/load_sample", methods=["POST"])
def load_sample():
    samples = [
        "[Sample_DSA_Notes.pdf]~NL~--- [Page 1] ---~NL~Complete C Program: Create and Display a Singly Linked List~NL~#include <stdio.h>~NL~#include <stdlib.h>~NL~struct node { int data; struct node *next; };~NL~int main() {~NL~    struct node *head = malloc(sizeof(struct node));~NL~    struct node *second = malloc(sizeof(struct node));~NL~    head->data = 10; head->next = second;~NL~    second->data = 20; second->next = NULL;~NL~    struct node *temp = head;~NL~    while (temp != NULL) { printf(\"%d -> \", temp->data); temp = temp->next; }~NL~    printf(\"NULL\\n\");~NL~    free(head); free(second);~NL~    return 0;~NL~}",
        "[Sample_DSA_Notes.pdf]~NL~--- [Page 2] ---~NL~Circular Ring Buffer in UART Embedded Systems:~NL~A circular buffer is a fixed-size data structure where the end wraps around to connect directly to the first element. Used in UART serial communication to buffer incoming sensor data from Bluetooth, DHT11 temperature sensors, and GSR modules without losing bytes.",
        "[Sample_DSA_Notes.pdf]~NL~--- [Page 3] ---~NL~Quick Sort Partition Algorithm:~NL~QUICK_SORT(A, low, high): Pick the last element as pivot, partition the array so elements smaller than pivot move left and larger elements move right, then recursively sort both sub-arrays. Average time complexity: O(N log N)."
    ]
    with open("notes.txt", "a", encoding="utf-8") as f:
        for s in samples:
            f.write("\n" + s)
    count = rebuild_vectors()
    return jsonify({"total": count, "sources": get_indexed_sources()})

@app.route("/upload_pdf", methods=["POST"])
def upload_pdf():
    if "pdf_file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["pdf_file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Please upload a valid .pdf file"}), 400

    clean_filename = file.filename.replace(" ", "_")
    pdf_bytes = file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    all_lines = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) < 30:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img)

        if not text.strip():
            continue

        all_lines.append(f"--- [Page {page_num}] ---")
        all_lines.extend(clean_pdf_lines(text.splitlines()))

    chunks = []
    current_lines = []
    current_len = 0

    for line in all_lines:
        current_lines.append(line)
        current_len += len(line) + 4
        if current_len >= 1200:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = current_lines[-3:]
            current_len = sum(len(l) + 4 for l in current_lines)

    if current_lines:
        chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))

    if not chunks:
        return jsonify({"error": "Could not extract text or handwriting from PDF"}), 400

    with open("notes.txt", "a", encoding="utf-8") as f:
        for chunk in chunks:
            f.write("\n" + chunk)

    total_count = rebuild_vectors()
    return jsonify({"added_chunks": len(chunks), "total": total_count, "sources": get_indexed_sources()})

@app.route("/clear", methods=["POST"])
def clear_notes():
    with open("notes.txt", "w", encoding="utf-8") as f:
        f.write("[System_Guide]~NL~Vault cleared! Upload a PDF or load Sample DSA Notes to begin.")
    total_count = rebuild_vectors()
    return jsonify({"total": total_count, "sources": get_indexed_sources()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)


