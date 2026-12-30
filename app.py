import os
os.environ["OMP_THREAD_LIMIT"] = "1"

import gc
import io
import re
import json
import difflib
import tempfile
import threading
import subprocess
import fitz  # PyMuPDF
import pytesseract
from PIL import Image, ImageDraw
from flask import Flask, render_template, request, jsonify, send_file, redirect
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB max upload

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File is too large (max 100 MB)"}), 413

CPP_BINARY = os.path.abspath(".\\semantisearch.exe" if os.name == "nt" else "./semantisearch")

if os.path.isdir("/data") and os.access("/data", os.W_OK):
    BASE_DATA_DIR = "/data"
else:
    BASE_DATA_DIR = os.path.join(tempfile.gettempdir(), "semantisearch_data")

os.makedirs(BASE_DATA_DIR, exist_ok=True)

workspace_cache = {}
global_lock = threading.Lock()
ocr_progress = {"active": False, "done": 0, "total": 0}

DEFAULT_SAMPLES = [
    "[Sample_DSA_Notes.pdf]~NL~--- [Page 1] ---~NL~Complete C Program: Create and Display a Singly Linked List~NL~#include <stdio.h>~NL~#include <stdlib.h>~NL~struct node { int data; struct node *next; };~NL~int main() {~NL~    struct node *head = malloc(sizeof(struct node));~NL~    struct node *second = malloc(sizeof(struct node));~NL~    head->data = 10; head->next = second;~NL~    second->data = 20; second->next = NULL;~NL~    struct node *temp = head;~NL~    while (temp != NULL) { printf(\"%d -> \", temp->data); temp = temp->next; }~NL~    printf(\"NULL\\n\");~NL~    free(head); free(second);~NL~    return 0;~NL~}",
    "[Sample_DSA_Notes.pdf]~NL~--- [Page 2] ---~NL~Circular Ring Buffer in UART Embedded Systems:~NL~A circular buffer is a fixed-size data structure where the end wraps around to connect directly to the first element. Used in UART serial communication to buffer incoming sensor data from Bluetooth, DHT11 temperature sensors, and GSR modules without losing bytes.",
    "[Sample_DSA_Notes.pdf]~NL~--- [Page 3] ---~NL~Quick Sort Partition Algorithm:~NL~QUICK_SORT(A, low, high): Pick the last element as pivot, partition the array so elements smaller than pivot move left and larger elements move right, then recursively sort both sub-arrays. Average time complexity: O(N log N)."
]

NOISE_PATTERNS = [
    r'^Data structures and Algorithms\s*$',
    r'^Basics of Electronics Technology\s*$',
    r'^Applied Physics\s*\(.*\)\s*$',
    r'^Case Study on A\s*/?\s*D and D\s*/?\s*A Converters\s*$',
    r'.*Page No\.\s*\d+.*$',
    r'^[SF]\.Y\.?\s*B\.?\s*Tech.*$',
    r'^MMCOE(\s*,?\s*Pune)?\s*$',
    r'^Page\s*\d+(\s*of\s*\d+)?$',
    r'^©\s*Faculty of Engineering.*$',
    r'^Also Read\s*:.*$',
    r'^[_\-=•\.]{5,}\s*$',
    r'^[\[\]⎡⎢⎣⎤⎥⎦\(\)\s]+$'
]

def get_workspace_id():
    raw = (
        request.headers.get("X-Workspace-ID")
        or request.args.get("ws")
        or (request.get_json(silent=True) or {}).get("workspace_id")
        or "default_guest"
    )
    clean_ws = re.sub(r'[^A-Za-z0-9_-]', '', str(raw))[:48]
    return clean_ws or "default_guest"

def get_ws_paths(ws_id):
    ws_dir = os.path.join(BASE_DATA_DIR, ws_id)
    os.makedirs(ws_dir, exist_ok=True)
    return {
        "dir": ws_dir,
        "notes": os.path.join(ws_dir, "notes.txt"),
        "vectors": os.path.join(ws_dir, "vectors.txt"),
        "query": os.path.join(ws_dir, "query.txt"),
        "shared_pdf": os.path.join(ws_dir, "latest_shared.pdf"),
        "shared_meta": os.path.join(ws_dir, "latest_shared.txt")
    }

def is_noise_line(text):
    clean = re.sub(r'\s+', ' ', text).strip()
    if not clean:
        return True
    return any(re.match(pat, clean, re.IGNORECASE) for pat in NOISE_PATTERNS)

def normalize_words(text, use_fuzzy=False, vocab_list=None):
    text = text.lower().replace("~nl~", " ").replace("~sp~", " ")
    text = (text.replace("liked list", "linked list")
                .replace("progarm", "program")
                .replace("elment", "element")
                .replace("inverselapalce", "inverse laplace")
                .replace("inverselaplace", "inverse laplace")
                .replace("lapalce", "laplace")
                .replace("kirchoff", "kirchhoff"))
    text = re.sub(r'\ba\s*/\s*d\b|\ba\s+d\b', 'ad adc analog to digital', text)
    text = re.sub(r'\bd\s*/\s*a\b|\bd\s+a\b', 'da dac digital to analog', text)
    if any(tok in text for tok in ("#include", "int main", "void ", "struct ", "malloc(")):
        text += " code program implementation c program"

    stemmed = re.sub(r'(ing|ed|es|e|s)\b', '', text)

    if use_fuzzy and vocab_list:
        tokens = re.findall(r'[a-z0-9]+', stemmed)
        corrected = []
        for tok in tokens:
            if len(tok) >= 4 and tok not in vocab_list:
                matches = difflib.get_close_matches(tok, vocab_list, n=1, cutoff=0.78)
                corrected.append(matches[0] if matches else tok)
            else:
                corrected.append(tok)
        return " ".join(corrected)

    return stemmed

def rebuild_vectors(ws_id, init_with_samples=True):
    paths = get_ws_paths(ws_id)
    with global_lock:
        if not os.path.exists(paths["notes"]):
            with open(paths["notes"], "w", encoding="utf-8") as f:
                if init_with_samples:
                    f.write("\n".join(DEFAULT_SAMPLES))
                else:
                    f.write("[System_Guide]~NL~Vault cleared! Upload a PDF or load Sample Notes to begin.")

        with open(paths["notes"], "r", encoding="utf-8") as f:
            seen = set()
            notes = []
            for line in f:
                s = line.strip()
                if s and s not in seen:
                    seen.add(s)
                    notes.append(s)

        if not notes:
            notes = ["[System_Guide]~NL~Vault is empty! Upload a PDF or add a note to begin."]
            with open(paths["notes"], "w", encoding="utf-8") as f:
                f.write(notes[0])

        clean_notes = [normalize_words(n, use_fuzzy=False) for n in notes]

        try:
            vec_model = TfidfVectorizer(
                stop_words="english",
                max_features=2500,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            tfidf_matrix = vec_model.fit_transform(clean_notes)
        except ValueError:
            vec_model = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b', max_features=2500)
            tfidf_matrix = vec_model.fit_transform([c if c.strip() else "document note" for c in clean_notes])

        vocab_list = [w for w in vec_model.vocabulary_.keys() if " " not in w and len(w) >= 4]

        n_components = min(64, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if n_components >= 2:
            svd_model = TruncatedSVD(n_components=n_components, random_state=42)
            embeddings = normalize(svd_model.fit_transform(tfidf_matrix))
        else:
            svd_model = None
            embeddings = normalize(tfidf_matrix.toarray())

        with open(paths["vectors"], "w", encoding="utf-8") as f:
            for note, vec in zip(notes, embeddings):
                safe_label = note.replace(" ", "~SP~")
                vec_str = " ".join(f"{val:.6f}" for val in vec)
                f.write(f"{safe_label} {vec_str}\n")

        workspace_cache[ws_id] = {
            "vectorizer": vec_model,
            "svd": svd_model,
            "vocab": vocab_list
        }
        count = len(notes)

    gc.collect()
    return count

def ensure_workspace_ready(ws_id):
    paths = get_ws_paths(ws_id)
    if ws_id not in workspace_cache or not os.path.exists(paths["vectors"]):
        rebuild_vectors(ws_id, init_with_samples=True)
    return workspace_cache[ws_id], paths

def get_indexed_sources(ws_id):
    _, paths = ensure_workspace_ready(ws_id)
    if not os.path.exists(paths["notes"]):
        return []
    sources = {}
    seen = set()
    with open(paths["notes"], "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line in seen:
                continue
            seen.add(line)
            if line.startswith("[") and "]" in line:
                tag = line[1:line.index("]")]
                if tag == "System_Guide":
                    continue
                sources[tag] = sources.get(tag, 0) + 1

    return [{"name": k, "chunks": v, "has_pdf": False} for k, v in sources.items()]

def fix_math_chars(txt):
    return (txt.replace("\uf03d", "=").replace("\uf02d", "-").replace("\uf02b", "+")
               .replace("\uf028", "(").replace("\uf029", ")")
               .replace("\uf0e6", "(").replace("\uf0e7", "(").replace("\uf0e8", "(")
               .replace("\uf0f6", ")").replace("\uf0f7", ")").replace("\uf0f8", ")")
               .replace("\uf0b4", "×").replace("\uf0b8", "÷").replace("\uf05c", "∴")
               .replace("\u00ad", "-").replace("\u200b", ""))

def extract_page_structured(page):
    page_dict = page.get_text("dict")
    spans = []
    for b in page_dict.get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            for sp in line.get("spans", []):
                txt = fix_math_chars(sp.get("text", "")).strip()
                if not txt or all("\uf000" <= c <= "\uf0ff" for c in txt):
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                spans.append((x0, y0, x1, y1, txt))

    if not spans:
        return fix_math_chars(page.get_text("text").strip())

    rows = []
    for x0, y0, x1, y1, txt in sorted(spans, key=lambda s: (round(s[1] / 4), s[0])):
        yc = (y0 + y1) / 2.0
        placed = False
        for r in rows:
            if abs(yc - r["yc"]) <= 5.5:
                r["items"].append((x0, y0, x1, y1, txt))
                r["yc"] = (r["yc"] * 0.75) + (yc * 0.25)
                placed = True
                break
        if not placed:
            rows.append({"yc": yc, "items": [(x0, y0, x1, y1, txt)]})

    rows.sort(key=lambda r: r["yc"])
    out_lines = []
    for r in rows:
        items = sorted(r["items"], key=lambda it: it[0])
        plain_row = " ".join(it[4] for it in items)
        if is_noise_line(plain_row):
            continue

        cols = [[items[0][4]]]
        max_x1 = items[0][2]
        for idx in range(1, len(items)):
            x0, y0, x1, y1, txt = items[idx]
            gap = x0 - max_x1
            if gap >= 18.0:
                cols.append([txt])
            else:
                cols[-1].append(txt)
            if x1 > max_x1:
                max_x1 = x1

        if len(cols) >= 2:
            cells = [" ".join(c).strip() for c in cols]
            out_lines.append("| " + " | ".join(cells) + " |")
        else:
            out_lines.append(" ".join(cols[0]))

    return "\n".join(out_lines).strip()

def clean_pdf_lines(raw_lines):
    filtered = []
    for line in raw_lines:
        if line.startswith("| ") and line.endswith(" |"):
            plain_from_pipe = line.strip("| ").replace(" | ", " ")
            if is_noise_line(plain_from_pipe):
                continue
            filtered.append(line)
            continue

        if re.match(r'^(\s{2,}|\t|#include|#define|void |int |char |float |bool |struct |typedef |if\s*\(|else|for\s*\(|while\s*\(|switch\s*\(|case |return |printf|scanf|\{|\})', line):
            s = line.rstrip()
        else:
            s = re.sub(r'\s+', ' ', line).strip()

        if is_noise_line(s):
            continue

        s = re.sub(r'\s+([A-D]\-\s+[A-Z])', r'\n• \1', s)
        for sub in s.splitlines():
            if sub.strip() and not is_noise_line(sub.strip()):
                filtered.append(sub.strip())

    normalized_tables = []
    for line in filtered:
        if (
            normalized_tables
            and line.startswith("| ")
            and normalized_tables[-1].startswith("| ")
            and not re.match(r'^\|\s*(\d+|Sr\.?|S\.?\s*No)', line, re.IGNORECASE)
            and re.match(r'^\|\s*\d+\s*\|', normalized_tables[-1])
        ):
            prev_cells = [c.strip() for c in normalized_tables[-1].strip("| ").split("|")]
            curr_cells = [c.strip() for c in line.strip("| ").split("|")]
            if len(curr_cells) == len(prev_cells) - 1:
                curr_cells.insert(0, "")
            if len(curr_cells) == len(prev_cells):
                combined = [
                    (prev_cells[i] + " " + curr_cells[i]).strip()
                    for i in range(len(prev_cells))
                ]
                normalized_tables[-1] = "| " + " | ".join(combined) + " |"
                continue
        normalized_tables.append(line)

    merged = []
    code_line_pat = re.compile(r'^(#include|#define|using\s+namespace|class\s+|void |int |char |float |double |bool |struct |typedef |if\s*\(|else|for\s*\(|while\s*\(|switch\s*\(|case |default:|return |printf|scanf|cout|cin|malloc|free|strcpy|//|/\*|\*|\{|\}|[a-zA-Z_]\w*\s*(\[.*\]|\-\>|\.|=|\())')

    for line in normalized_tables:
        if not merged:
            merged.append(line)
            continue

        prev = merged[-1]
        trimmed = line.strip()
        prev_trimmed = prev.strip()

        is_table = trimmed.startswith("| ") and trimmed.endswith(" |")
        prev_is_table = prev_trimmed.startswith("| ") and prev_trimmed.endswith(" |")
        is_code = bool(code_line_pat.match(trimmed))
        prev_is_code = bool(code_line_pat.match(prev_trimmed))
        is_heading = bool(re.match(r'^(Table\s+\d+|Figure\s+\d+|Fig\s*\d+|Unit\s+\d+|UNIT\s+[IVX]+|\d+(\.\d+)+[\s:\.\-\)]+|[A-Z]\.\s+|[A-Z][A-Za-z\s\(\)\-\/]{2,55}:|Step\s+\d+|Case\s+[Ss]tudy\s+\d+|CREATE\s+[A-Z\s]+|Simple C Program|C Program|Program|Question Bank)', trimmed))
        is_bullet = bool(re.match(r'^([•\-\*▪➢○❖●]|\d+[\.\)])\s+', trimmed))
        is_page_tag = trimmed.startswith("--- [Page ")
        prev_is_page_tag = prev_trimmed.startswith("--- [Page ")
        prev_ends_sentence = bool(re.search(r'[.!?:;\}]$', prev_trimmed))

        if is_table or prev_is_table or is_code or prev_is_code or is_heading or is_bullet or is_page_tag or prev_is_page_tag or prev_ends_sentence:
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
    topic_break_pat = re.compile(r'^(Unit\s+\d+|UNIT\s+[IVX]+|\d+\.\d+[:\.\)\s-]+|Simple C Program|C Program|Program\s*:|Code\s*:|Case\s+[Ss]tudy\s+\d+)', re.IGNORECASE)
    qbank_pat = re.compile(r'^Question Bank', re.IGNORECASE)

    def get_overlap_lines(lines_buf, target_chars=450):
        overlap = []
        total = 0
        for item in reversed(lines_buf):
            if item.startswith("--- [Page "):
                continue
            overlap.insert(0, item)
            total += len(item)
            if total >= target_chars:
                break
        return overlap

    for line in all_lines:
        trimmed = line.strip()
        is_qbank_start = bool(qbank_pat.match(trimmed))
        is_new_topic = bool(topic_break_pat.match(trimmed))

        if is_qbank_start and current_len >= 150 and brace_depth <= 0:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = []
            current_len = 0
        elif current_len >= 1100 and is_new_topic and brace_depth <= 0:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = get_overlap_lines(current_lines, 350)
            current_len = sum(len(x) + 4 for x in current_lines)

        current_lines.append(line)
        current_len += len(line) + 4
        brace_depth += line.count("{") - line.count("}")

        if current_len >= 2400 and brace_depth <= 0:
            chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
            current_lines = get_overlap_lines(current_lines, 450)
            current_len = sum(len(x) + 4 for x in current_lines)

    if current_lines:
        chunks.append(f"[{clean_filename}]~NL~" + "~NL~".join(current_lines))
    return chunks

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/sources", methods=["GET"])
def sources():
    ws_id = get_workspace_id()
    return jsonify({"sources": get_indexed_sources(ws_id)})

@app.route("/upload_progress", methods=["GET"])
def upload_progress():
    return jsonify(ocr_progress)

@app.route("/delete_source", methods=["POST"])
def delete_source():
    ws_id = get_workspace_id()
    _, paths = ensure_workspace_ready(ws_id)
    source_name = (request.get_json(silent=True) or {}).get("name", "").strip()
    if not source_name:
        return jsonify({"error": "Missing source name"}), 400

    prefix = f"[{source_name}]"
    with global_lock:
        if os.path.exists(paths["notes"]):
            with open(paths["notes"], "r", encoding="utf-8") as f:
                kept = [line.strip() for line in f if line.strip() and not line.strip().startswith(prefix)]
            with open(paths["notes"], "w", encoding="utf-8") as f:
                f.write("\n".join(kept))

    total_count = rebuild_vectors(ws_id, init_with_samples=False)
    return jsonify({"total": total_count, "sources": get_indexed_sources(ws_id)})

@app.route("/search", methods=["POST"])
def search():
    ws_id = get_workspace_id()
    query = (request.get_json(silent=True) or {}).get("query", "").strip()
    if not query:
        return jsonify({"error": "Empty query"})

    model_bundle, paths = ensure_workspace_ready(ws_id)
    with global_lock:
        clean_query = normalize_words(query, use_fuzzy=True, vocab_list=model_bundle["vocab"])
        q_tfidf = model_bundle["vectorizer"].transform([clean_query])
        if model_bundle["svd"] is not None:
            q_vec = normalize(model_bundle["svd"].transform(q_tfidf))[0]
        else:
            q_vec = normalize(q_tfidf.toarray())[0]

        with open(paths["query"], "w", encoding="utf-8") as f:
            f.write(" ".join(f"{val:.6f}" for val in q_vec))

        result = subprocess.run([CPP_BINARY], cwd=paths["dir"], capture_output=True, text=True)

    try:
        raw_out = result.stdout.strip()
        if not raw_out:
            return jsonify({"error": f"Search engine returned empty output (code {result.returncode})"})

        parsed = json.loads(raw_out)
        if "error" in parsed:
            return jsonify(parsed)

        q_lower = clean_query.lower()
        wants_questions = any(w in q_lower for w in ("question bank", "exam", "marks", "btl", "q.1", "q.2"))
        is_definition_query = any(query.lower().startswith(p) for p in ("what is", "what are", "define", "explain", "introduction"))

        unique_matches = []
        seen_texts = set()
        for m in parsed.get("matches", []):
            txt = m["text"]
            if txt in seen_texts:
                continue
            seen_texts.add(txt)

            score = m["score"]
            low_txt = txt.lower().replace("liked list", "linked list")

            toc_lines = len(re.findall(r'\|\s*\d{1,3}\s*\|', txt))
            if toc_lines >= 4:
                score -= 35

            is_qbank = ("Question Bank" in txt) or ("Q. No." in txt and "Marks" in txt) or len(re.findall(r'\bQ\.\d+\b', txt)) >= 3
            if is_qbank and not wants_questions:
                score -= 35

            if is_definition_query:
                if "--- [page 1] ---" in low_txt or "--- [page 2] ---" in low_txt:
                    score += 10
                if any(k in low_txt for k in ("introduction", "definition", "is a device", "converts analog", "converts digital", "overview")):
                    score += 8

            core_terms = [w for w in re.findall(r'[a-z]{3,}', q_lower) if w not in ("code", "complete", "program", "what", "the", "for", "with", "using")]
            if core_terms and all(term in low_txt for term in core_terms):
                score += 12

            if "singly" in q_lower and "doubly" not in q_lower and "doubly linked list" in low_txt:
                score -= 12

            m["_sort_score"] = score
            unique_matches.append(m)

        unique_matches.sort(key=lambda x: x["_sort_score"], reverse=True)
        for idx, m in enumerate(unique_matches, start=1):
            m["rank"] = idx
            m.pop("_sort_score", None)

        parsed["matches"] = unique_matches
        return jsonify(parsed)
    except Exception as e:
        return jsonify({"error": f"Engine parse error: {str(e)}"})

@app.route("/add_note", methods=["POST"])
def add_note():
    ws_id = get_workspace_id()
    _, paths = ensure_workspace_ready(ws_id)
    new_note = (request.get_json(silent=True) or {}).get("note", "").strip()
    if new_note:
        formatted = new_note.replace("\n", "~NL~")
        with global_lock:
            with open(paths["notes"], "a", encoding="utf-8") as f:
                f.write("\n[Manual_Note]~NL~" + formatted)
        count = rebuild_vectors(ws_id, init_with_samples=False)
        return jsonify({"status": "added", "total": count, "sources": get_indexed_sources(ws_id)})
    return jsonify({"error": "Empty note"})

@app.route("/load_sample", methods=["POST"])
def load_sample():
    ws_id = get_workspace_id()
    _, paths = ensure_workspace_ready(ws_id)
    with global_lock:
        with open(paths["notes"], "a", encoding="utf-8") as f:
            for s in DEFAULT_SAMPLES:
                f.write("\n" + s)
    count = rebuild_vectors(ws_id, init_with_samples=False)
    return jsonify({"total": count, "sources": get_indexed_sources(ws_id)})

@app.route("/index_text", methods=["POST"])
def index_text():
    try:
        ws_id = get_workspace_id()
        _, paths = ensure_workspace_ready(ws_id)
        data = request.get_json(silent=True) or {}
        raw_filename = data.get("filename", "Uploaded_Notes.pdf")
        pages_dict = data.get("pages", {})
        is_first_batch = data.get("is_first_batch", True)

        if not pages_dict:
            return jsonify({"error": "No extracted text received"}), 400

        clean_filename = re.sub(r'[^A-Za-z0-9._-]', '_', raw_filename)
        page_texts_int = {int(k): str(v) for k, v in pages_dict.items() if str(v).strip()}

        chunks = make_chunks_from_pages(clean_filename, page_texts_int)
        if not chunks:
            return jsonify({"error": "No readable text found in pages"}), 400

        prefix = f"[{clean_filename}]"
        with global_lock:
            existing = []
            if os.path.exists(paths["notes"]):
                with open(paths["notes"], "r", encoding="utf-8") as f:
                    if is_first_batch:
                        existing = [l.strip() for l in f if l.strip() and not l.strip().startswith(prefix)]
                    else:
                        existing = [l.strip() for l in f if l.strip()]

            with open(paths["notes"], "w", encoding="utf-8") as f:
                f.write("\n".join(existing + chunks))

        total_count = rebuild_vectors(ws_id, init_with_samples=False)
        return jsonify({
            "added_chunks": len(chunks),
            "total": total_count,
            "sources": get_indexed_sources(ws_id)
        })
    except Exception as e:
        gc.collect()
        return jsonify({"error": f"Indexing failed: {str(e)}"}), 500

@app.route("/upload_pdf", methods=["POST"])
def upload_pdf():
    global ocr_progress
    temp_pdf_path = None
    try:
        ws_id = get_workspace_id()
        _, paths = ensure_workspace_ready(ws_id)

        if "pdf_file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["pdf_file"]
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Please upload a valid .pdf file"}), 400

        clean_filename = re.sub(r'[^A-Za-z0-9._-]', '_', file.filename)
        fd, temp_pdf_path = tempfile.mkstemp(suffix=".pdf", dir=paths["dir"])
        os.close(fd)
        file.save(temp_pdf_path)

        doc = fitz.open(temp_pdf_path)
        total_pages = len(doc)
        ocr_progress = {"active": True, "done": 0, "total": total_pages}
        final_page_texts = {}
        scanned_page_nums = []
        text_pages_count = 0

        for page_num, page in enumerate(doc, start=1):
            text = extract_page_structured(page)
            if len(text) >= 40:
                text_pages_count += 1
                final_page_texts[page_num] = text
            else:
                scanned_page_nums.append(page_num)
            ocr_progress["done"] = page_num

        is_scanned_pdf = (text_pages_count / max(total_pages, 1)) < 0.20
        if is_scanned_pdf and scanned_page_nums:
            ocr_progress = {"active": True, "done": 0, "total": len(scanned_page_nums)}
            for pnum in scanned_page_nums:
                pix = doc[pnum - 1].get_pixmap(dpi=95, colorspace=fitz.csGRAY)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                del pix
                ocr_text = pytesseract.image_to_string(img, config="--oem 1 --psm 6 -c tessedit_do_invert=0")
                img.close()
                if ocr_text.strip():
                    final_page_texts[pnum] = ocr_text
                ocr_progress["done"] += 1
                gc.collect()

        doc.close()
        gc.collect()
        ocr_progress["active"] = False

        chunks = make_chunks_from_pages(clean_filename, final_page_texts)
        if not chunks:
            return jsonify({"error": "Could not extract text or handwriting from PDF"}), 400

        prefix = f"[{clean_filename}]"
        with global_lock:
            existing = []
            if os.path.exists(paths["notes"]):
                with open(paths["notes"], "r", encoding="utf-8") as f:
                    existing = [l.strip() for l in f if l.strip() and not l.strip().startswith(prefix)]
            with open(paths["notes"], "w", encoding="utf-8") as f:
                f.write("\n".join(existing + chunks))

        total_count = rebuild_vectors(ws_id, init_with_samples=False)
        return jsonify({
            "added_chunks": len(chunks),
            "total": total_count,
            "sources": get_indexed_sources(ws_id)
        })
    except Exception as e:
        ocr_progress["active"] = False
        gc.collect()
        return jsonify({"error": f"PDF processing failed: {str(e)}"}), 500
    finally:
        if temp_pdf_path and os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)

@app.route("/share-pdf", methods=["POST"])
def share_pdf_fallback():
    ws_id = get_workspace_id()
    _, paths = ensure_workspace_ready(ws_id)
    file = request.files.get("pdf_file")
    if file and file.filename:
        file.save(paths["shared_pdf"])
        with open(paths["shared_meta"], "w", encoding="utf-8") as f:
            f.write(file.filename)
    return redirect("/?server_shared=1")

@app.route("/get_shared_pdf", methods=["GET"])
def get_shared_pdf():
    ws_id = get_workspace_id()
    _, paths = ensure_workspace_ready(ws_id)
    if not os.path.exists(paths["shared_pdf"]):
        return jsonify({"error": "No shared PDF"}), 404
    fname = "Shared_Notes.pdf"
    if os.path.exists(paths["shared_meta"]):
        with open(paths["shared_meta"], "r", encoding="utf-8") as f:
            fname = f.read().strip() or fname
    resp = send_file(paths["shared_pdf"], mimetype="application/pdf", download_name=fname)
    resp.headers["X-Filename"] = fname
    return resp

@app.route("/clear", methods=["POST"])
def clear_notes():
    ws_id = get_workspace_id()
    _, paths = ensure_workspace_ready(ws_id)
    with global_lock:
        with open(paths["notes"], "w", encoding="utf-8") as f:
            f.write("[System_Guide]~NL~Vault cleared! Upload a PDF or load Sample DSA Notes to begin.")
    total_count = rebuild_vectors(ws_id, init_with_samples=False)
    return jsonify({"total": total_count, "sources": get_indexed_sources(ws_id)})

@app.route("/static/icon-<int:size>.png")
def pwa_icon(size):
    size = 512 if size >= 512 else 192
    img = Image.new("RGBA", (size, size), (37, 99, 235, 255))
    draw = ImageDraw.Draw(img)
    pad = int(size * 0.18)
    draw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=int(size * 0.18), fill=(255, 255, 255, 255))
    inner = int(size * 0.34)
    draw.ellipse([inner, inner, size - inner, size - inner], fill=(37, 99, 235, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
