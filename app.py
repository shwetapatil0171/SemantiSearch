import io
import os
import re
import json
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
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
index_lock = threading.Lock()
bg_status = {"running": False, "done": 0, "total": 0}

def normalize_words(text):
    text = text.lower().replace("~nl~", " ").replace("~sp~", " ")
    # Fix common typos found in study PDFs so semantic search still matches cleanly
    text = text.replace("liked list", "linked list").replace("progarm", "program").replace("elment", "element")
    if any(tok in text for tok in ("#include", "int main", "void ", "struct ", "malloc(")):
        text += " code program implementation c program"
    return re.sub(r'(ing|ed|es|e|s)\b', '', text)

def rebuild_vectors():
    global vectorizer, svd
    with index_lock:
        if not os.path.exists("notes.txt"):
            with open("notes.txt", "w", encoding="utf-8") as f:
                f.write("[System_Guide]~NL~Welcome to SemantiSearch! Upload a PDF or load the Sample DSA Notes to test instant retrieval.")

        with open("notes.txt", "r", encoding="utf-8") as f:
            seen = set()
            notes = []
            for line in f:
                s = line.strip()
                if s and s not in seen:
                    seen.add(s)
                    notes.append(s)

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
    seen = set()
    with open("notes.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line in seen:
                continue
            seen.add(line)
            if line.startswith("[") and "]" in line:
                tag = line[1:line.index("]")]
                sources[tag] = sources.get(tag, 0) + 1
    return [{"name": k, "chunks": v} for k, v in sources.items()]

def clean_pdf_lines(raw_lines):
    noise_patterns = [
        r'^Data structures and Algorithms\s*$',
        r'^Applied Physics\s*\(.*\)\s*$',
        r'^[SF]\.Y\.?\s*B\.?\s*Tech.*Page No\.\s*\d+.*$',
        r'^Page\s*\d+(\s*of\s*\d+)?$',
        r'^[\[\]⎡⎢⎣⎤⎥⎦\(\)\s]+$'
    ]
    filtered = []
    for line in raw_lines:
        if re.match(r'^(\s{2,}|\t|#include|#define|void |int |char |float |bool |struct |typedef |if\s*\(|else|for\s*\(|while\s*\(|switch\s*\(|case |return |printf|scanf|\{|\})', line):
            s = line.rstrip()
        else:
            s = re.sub(r'\s+', ' ', line).strip()

        if not s:
            continue
        if any(re.match(pat, s.strip(), re.IGNORECASE) for pat in noise_patterns):
            continue
        filtered.append(s)

    merged = []
    code_line_pat = re.compile(r'^(#include|#define|void |int |char |float |bool |struct |typedef |if\s*\(|else|for\s*\(|while\s*\(|switch\s*\(|case |default:|return |printf|scanf|malloc|free|strcpy|//|/\*|\*|\{|\}|[a-zA-Z_]\w*\s*(\[.*\]|\-\>|\.|=|\())')

    for line in filtered:
        if not merged:
            merged.append(line)
            continue

        prev = merged[-1]
        trimmed = line.strip()
        prev_trimmed = prev.strip()

        is_code = bool(code_line_pat.match(trimmed))
        prev_is_code = bool(code_line_pat.match(prev_trimmed))
        is_heading = bool(re.match(r'^(Unit\s+\d+|UNIT\s+[IVX]+|\d+(\.\d+)*[:\.\)]\s+|[A-Z]\.\s+|[A-Z][A-Za-z\s\(\)\-\/]{2,55}:|Step\s+\d+|Case\s+[Ss]tudy\s+\d+|CREATE\s+[A-Z\s]+|Simple C Program|C Program|Question Bank)', trimmed))
        is_bullet = bool(re.match(r'^([•\-\*▪➢○❖●]|\d+[\.\)])\s+', trimmed))
        is_page_tag = trimmed.startswith("--- [Page ")
        prev_is_page_tag = prev_trimmed.startswith("--- [Page ")
        prev_ends_sentence = bool(re.search(r'[.!?:;\}]$', prev_trimmed))

        if is_code or prev_is_code or is_heading or is_bullet or is_page_tag or prev_is_page_tag or prev_ends_sentence or len(trimmed) <= 15:
            merged.append(line)
        else:
            merged[-1] = prev + " " + trimmed

    return merged

def make_chunks_from_pages(clean_filename, page_texts_dict):
    all_lines = []
    for page_num in sorted(page_texts_dict.keys()):
        all_lines.append(f"--- [Page {page_num}] ---")
        all_lines.extend(clean_pdf_lines(page_texts_dict[page_num].splitlines()))

    chunks = []
    current_lines = []
    current_len = 0
    brace_depth = 0
    topic_break_pat = re.compile(r'^(Unit\s+\d+|UNIT\s+[IVX]+|\d+\.\d+[:\.\)]\s+|Simple C Program|C Program|Program\s*:|Code\s*:|Case\s+[Ss]tudy\s+\d+)', re.IGNORECASE)
    qbank_pat = re.compile(r'^Question Bank', re.IGNORECASE)

    for line in all_lines:
        trimmed = line.strip()
        is_qbank_start = bool(qbank_pat.match(trimmed))
        is_new_topic = bool(topic_break_pat.match(trimmed))

        # Always isolate Question Bank sections so they never mix with previous code pages
        if is_qbank_start and current_len >= 150 and brace_depth <= 0:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = []
            current_len = 0
        elif current_len >= 1100 and is_new_topic and brace_depth <= 0:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = []
            current_len = 0

        current_lines.append(line)
        current_len += len(line) + 4
        brace_depth += line.count("{") - line.count("}")

        if current_len >= 2600 and brace_depth <= 0:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = []
            current_len = 0

    if current_lines:
        chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
    return chunks

def ocr_single_page(page_data):
    page_num, png_bytes = page_data
    img = Image.open(io.BytesIO(png_bytes))
    text = pytesseract.image_to_string(img, config="--oem 1 --psm 6")
    return page_num, text

def background_ocr_worker(clean_filename, remaining_tasks, total_pages):
    global bg_status
    try:
        batch_size = 12
        for i in range(0, len(remaining_tasks), batch_size):
            batch = remaining_tasks[i:i + batch_size]
            batch_texts = {}
            with ThreadPoolExecutor(max_workers=4) as executor:
                for page_num, ocr_text in executor.map(ocr_single_page, batch):
                    if ocr_text.strip():
                        batch_texts[page_num] = ocr_text
                    bg_status["done"] += 1

            if batch_texts:
                new_chunks = make_chunks_from_pages(clean_filename, batch_texts)
                with index_lock:
                    with open("notes.txt", "a", encoding="utf-8") as f:
                        for c in new_chunks:
                            f.write("\n" + c)
                rebuild_vectors()
    finally:
        bg_status["running"] = False

rebuild_vectors()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/sources", methods=["GET"])
def sources():
    return jsonify({"sources": get_indexed_sources(), "bg_status": bg_status})

@app.route("/search", methods=["POST"])
def search():
    query = request.json.get("query", "").strip()
    if not query:
        return jsonify({"error": "Empty query"})

    with index_lock:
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
        wants_questions = any(w in query.lower() for w in ("question bank", "exam", "marks", "btl", "q.1", "q.2"))

        unique_matches = []
        seen_texts = set()
        for m in parsed.get("matches", []):
            txt = m["text"]
            if txt in seen_texts:
                continue
            seen_texts.add(txt)

            is_qbank = ("Question Bank" in txt) or ("Q. No." in txt and "Marks" in txt) or len(re.findall(r'\bQ\.\d+\b', txt)) >= 3
            adjusted_score = m["score"] - (35 if (is_qbank and not wants_questions) else 0)
            m["_sort_score"] = adjusted_score
            unique_matches.append(m)

        unique_matches.sort(key=lambda x: x["_sort_score"], reverse=True)
        for idx, m in enumerate(unique_matches, start=1):
            m["rank"] = idx
            m.pop("_sort_score", None)

        parsed["matches"] = unique_matches
        return jsonify(parsed)
    except Exception:
        return jsonify({"error": "Engine parse error", "raw": result.stdout})

@app.route("/add_note", methods=["POST"])
def add_note():
    new_note = request.json.get("note", "").strip()
    if new_note:
        formatted = new_note.replace("\n", "~NL~")
        with index_lock:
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
    with index_lock:
        with open("notes.txt", "a", encoding="utf-8") as f:
            for s in samples:
                f.write("\n" + s)
    count = rebuild_vectors()
    return jsonify({"total": count, "sources": get_indexed_sources()})

@app.route("/upload_pdf", methods=["POST"])
def upload_pdf():
    global bg_status
    if "pdf_file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["pdf_file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Please upload a valid .pdf file"}), 400

    clean_filename = file.filename.replace(" ", "_")
    pdf_bytes = file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    extracted_pages = []
    text_pages_count = 0
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) >= 40:
            text_pages_count += 1
        extracted_pages.append((page_num, page, text))

    is_scanned_pdf = (text_pages_count / max(len(doc), 1)) < 0.20

    ocr_tasks = []
    final_page_texts = {}

    for page_num, page, text in extracted_pages:
        if len(text) >= 40:
            final_page_texts[page_num] = text
        elif is_scanned_pdf:
            pix = page.get_pixmap(dpi=130)
            ocr_tasks.append((page_num, pix.tobytes("png")))

    immediate_tasks = ocr_tasks[:10]
    remaining_tasks = ocr_tasks[10:]

    if immediate_tasks:
        with ThreadPoolExecutor(max_workers=4) as executor:
            for page_num, ocr_text in executor.map(ocr_single_page, immediate_tasks):
                if ocr_text.strip():
                    final_page_texts[page_num] = ocr_text

    chunks = make_chunks_from_pages(clean_filename, final_page_texts)
    if not chunks and not remaining_tasks:
        return jsonify({"error": "Could not extract text or handwriting from PDF"}), 400

    if chunks:
        with index_lock:
            with open("notes.txt", "a", encoding="utf-8") as f:
                for chunk in chunks:
                    f.write("\n" + chunk)
        total_count = rebuild_vectors()
    else:
        total_count = len(get_indexed_sources())

    if remaining_tasks:
        bg_status = {"running": True, "done": len(immediate_tasks), "total": len(ocr_tasks)}
        t = threading.Thread(
            target=background_ocr_worker,
            args=(clean_filename, remaining_tasks, len(doc)),
            daemon=True
        )
        t.start()

    return jsonify({
        "added_chunks": len(chunks),
        "total": total_count,
        "sources": get_indexed_sources(),
        "background_ocr": bool(remaining_tasks)
    })

@app.route("/clear", methods=["POST"])
def clear_notes():
    with index_lock:
        with open("notes.txt", "w", encoding="utf-8") as f:
            f.write("[System_Guide]~NL~Vault cleared! Upload a PDF or load Sample DSA Notes to begin.")
    total_count = rebuild_vectors()
    return jsonify({"total": total_count, "sources": get_indexed_sources()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)


