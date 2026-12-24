import os
os.environ["OMP_THREAD_LIMIT"] = "1"

import gc
import io
import re
import json
import shutil
import tempfile
import threading
import subprocess
import fitz
import pytesseract

from PIL import Image
from flask import Flask, render_template, request, jsonify

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

CPP_BINARY = os.path.abspath(
    ".\\semantisearch.exe" if os.name == "nt" else "./semantisearch"
)

if os.path.isdir("/data") and os.access("/data", os.W_OK):
    DATA_DIR = "/data"
else:
    DATA_DIR = os.path.join(tempfile.gettempdir(), "semantisearch_data")

os.makedirs(DATA_DIR, exist_ok=True)

NOTES_FILE = os.path.join(DATA_DIR, "notes.txt")
VECTORS_FILE = os.path.join(DATA_DIR, "vectors.txt")
QUERY_FILE = os.path.join(DATA_DIR, "query.txt")

if not os.path.exists(NOTES_FILE) and os.path.exists("notes.txt"):
    shutil.copyfile("notes.txt", NOTES_FILE)

vectorizer = None
svd = None

index_lock = threading.RLock()

ocr_progress = {
    "active": False,
    "done": 0,
    "total": 0
}


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_words(text):

    text = text.lower().replace("~nl~", " ").replace("~sp~", " ")

    text = (
        text.replace("liked list", "linked list")
            .replace("progarm", "program")
            .replace("elment", "element")
            .replace("inverselapalce", "inverse laplace")
            .replace("inverselaplace", "inverse laplace")
            .replace("lapalce", "laplace")
            .replace("kirchoff", "kirchhoff")
    )

    text = re.sub(
        r'\ba\s*/\s*d\b|\ba\s+d\b',
        'ad adc analog to digital',
        text
    )

    text = re.sub(
        r'\bd\s*/\s*a\b|\bd\s+a\b',
        'da dac digital to analog',
        text
    )

    if any(tok in text for tok in (
        "#include", "int main", "void ", "struct ", "malloc("
    )):
        text += " code program implementation c program"

    return re.sub(r'(ing|ed|es|e|s)\b', '', text)


# =========================================================
# VECTOR GENERATION
# =========================================================

def rebuild_vectors():

    global vectorizer, svd

    with index_lock:

        if not os.path.exists(NOTES_FILE):

            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "[System_Guide]~NL~Welcome to SemantiSearch! "
                    "Upload a PDF or load the Sample DSA Notes."
                )

        with open(NOTES_FILE, "r", encoding="utf-8") as f:

            seen = set()
            notes = []

            for line in f:

                s = line.strip()

                if s and s not in seen:
                    seen.add(s)
                    notes.append(s)

        if not notes:

            notes = [
                "[System_Guide]~NL~Vault is empty! Upload a PDF or add a note."
            ]

            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                f.write(notes[0])

        clean_notes = [normalize_words(n) for n in notes]

        # Prevent empty vocabulary errors.
        valid_notes = [
            note if note.strip() else "document content"
            for note in clean_notes
        ]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=2500,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b"
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(valid_notes)

        except ValueError:

            vectorizer = TfidfVectorizer(
                max_features=2500,
                token_pattern=r"(?u)\b\w+\b"
            )

            tfidf_matrix = vectorizer.fit_transform([
                note if note.strip() else "document"
                for note in valid_notes
            ])

        n_components = min(
            64,
            tfidf_matrix.shape[0] - 1,
            tfidf_matrix.shape[1] - 1
        )

        if n_components >= 2:

            svd = TruncatedSVD(
                n_components=n_components,
                random_state=42
            )

            embeddings = normalize(
                svd.fit_transform(tfidf_matrix)
            )

        else:

            svd = None

            embeddings = normalize(
                tfidf_matrix.toarray()
            )

        with open(VECTORS_FILE, "w", encoding="utf-8") as f:

            for note, vec in zip(notes, embeddings):

                safe_label = note.replace(" ", "~SP~")

                vec_str = " ".join(
                    f"{val:.6f}" for val in vec
                )

                f.write(f"{safe_label} {vec_str}\n")

        count = len(notes)

    gc.collect()

    return count


# =========================================================
# SOURCE MANAGEMENT
# =========================================================

def get_indexed_sources():

    if not os.path.exists(NOTES_FILE):
        return []

    sources = {}
    seen = set()

    with open(NOTES_FILE, "r", encoding="utf-8") as f:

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

    return [
        {
            "name": k,
            "chunks": v,
            "has_pdf": False
        }
        for k, v in sources.items()
    ]


# =========================================================
# MATHEMATICAL CHARACTER CLEANUP
# =========================================================

def fix_math_chars(txt):

    replacements = {
        "\uf03d": "=",
        "\uf02d": "-",
        "\uf02b": "+",
        "\uf028": "(",
        "\uf029": ")",
        "\uf0e6": "(",
        "\uf0e7": "(",
        "\uf0e8": "(",
        "\uf0f6": ")",
        "\uf0f7": ")",
        "\uf0f8": ")",
        "\uf0b4": "×",
        "\uf0b8": "÷",
        "\uf05c": "∴",
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00d7": "×",
        "\u00f7": "÷",
        "\u2264": "≤",
        "\u2265": "≥",
        "\u2260": "≠",
        "\u221e": "∞",
        "\u222b": "∫",
        "\u2211": "Σ",
        "\u2202": "∂",
        "\u03c0": "π",
        "\u03b8": "θ",
        "\u03bb": "λ",
        "\u03c9": "ω"
    }

    for old, new in replacements.items():
        txt = txt.replace(old, new)

    return txt


# =========================================================
# STRUCTURED PDF EXTRACTION
# =========================================================

def extract_page_structured(page):

    """
    Extract PDF text while preserving text lines,
    block boundaries, mathematical symbols and spacing.

    Superscripts and subscripts are detected heuristically.
    """

    data = page.get_text("dict", sort=True)

    output = []

    for block in data.get("blocks", []):

        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            if not spans:
                continue

            spans = sorted(
                spans,
                key=lambda s: (
                    s["bbox"][0],
                    s["bbox"][1]
                )
            )

            line_text = []
            previous_span = None
            base_span = None

            for span in spans:

                raw = fix_math_chars(
                    span.get("text", "")
                )

                if not raw.strip():
                    continue

                if not base_span:
                    base_span = span

                if previous_span:

                    previous_x1 = previous_span["bbox"][2]
                    current_x0 = span["bbox"][0]

                    gap = current_x0 - previous_x1

                    average_size = (
                        previous_span.get("size", 10)
                        + span.get("size", 10)
                    ) / 2

                    if gap > average_size * 0.20:
                        line_text.append(" ")

                    base_y = (
                        base_span["bbox"][1]
                        + base_span["bbox"][3]
                    ) / 2

                    current_y = (
                        span["bbox"][1]
                        + span["bbox"][3]
                    ) / 2

                    base_size = base_span.get("size", 10)
                    current_size = span.get("size", 10)

                    smaller = current_size < base_size * 0.85

                    if smaller and current_y < base_y - base_size * 0.15:

                        line_text.append("^{")
                        line_text.append(raw)
                        line_text.append("}")

                        previous_span = span
                        continue

                    if smaller and current_y > base_y + base_size * 0.15:

                        line_text.append("_{")
                        line_text.append(raw)
                        line_text.append("}")

                        previous_span = span
                        continue

                line_text.append(raw)

                previous_span = span

            result = "".join(line_text).strip()

            if result:
                output.append(result)

        output.append("")

    text = "\n".join(output)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# =========================================================
# PDF LINE CLEANING
# =========================================================

def clean_pdf_lines(raw_lines):

    noise_patterns = [

        r'^Data structures and Algorithms\s*$',
        r'^Applied Physics\s*\(.*\)\s*$',
        r'^Case Study on A\s*/?\s*D and D\s*/?\s*A Converters\s*$',
        r'^[SF]\.Y\.?\s*B\.?\s*Tech.*Page No\.\s*\d+.*$',
        r'^Page\s*\d+(\s*of\s*\d+)?$',
        r'^[\[\]⎡⎢⎣⎤⎥⎦\(\)\s]+$'

    ]

    filtered = []

    for line in raw_lines:

        if line.startswith("| ") and line.endswith(" |"):

            filtered.append(line)
            continue

        if re.match(
            r'^(\s{2,}|\t|#include|#define|void |int |char |float |bool |struct |typedef |if\s*\(|else|for\s*\(|while\s*\(|switch\s*\(|case |return |printf|scanf|\{|\})',
            line
        ):

            s = line.rstrip()

        else:

            s = re.sub(r'\s+', ' ', line).strip()

        if not s:
            continue

        if any(
            re.match(pat, s.strip(), re.IGNORECASE)
            for pat in noise_patterns
        ):
            continue

        filtered.append(s)

    merged = []

    code_line_pat = re.compile(
        r'^(#include|#define|void |int |char |float |bool |struct |typedef |if\s*\(|else|for\s*\(|while\s*\(|switch\s*\(|case |default:|return |printf|scanf|malloc|free|strcpy|//|/\*|\*|\{|\}|[a-zA-Z_]\w*\s*(\[.*\]|\-\>|\.|=|\())'
    )

    for line in filtered:

        if not merged:

            merged.append(line)
            continue

        prev = merged[-1]

        trimmed = line.strip()
        prev_trimmed = prev.strip()

        is_table = (
            trimmed.startswith("| ")
            and trimmed.endswith(" |")
        )

        prev_is_table = (
            prev_trimmed.startswith("| ")
            and prev_trimmed.endswith(" |")
        )

        is_code = bool(code_line_pat.match(trimmed))
        prev_is_code = bool(code_line_pat.match(prev_trimmed))

        is_heading = bool(
            re.match(
                r'^(Unit\s+\d+|UNIT\s+[IVX]+|\d+(\.\d+)*[:\.\)]\s+|[A-Z]\.\s+|[A-Z][A-Za-z\s\(\)\-\/]{2,55}:|Step\s+\d+|Case\s+[Ss]tudy\s+\d+|CREATE\s+[A-Z\s]+|Simple C Program|C Program|Question Bank)',
                trimmed
            )
        )

        is_bullet = bool(
            re.match(
                r'^([•\-\*▪➢○❖●]|\d+[\.\)])\s+',
                trimmed
            )
        )

        is_page_tag = trimmed.startswith("--- [Page ")
        prev_is_page_tag = prev_trimmed.startswith("--- [Page ")

        prev_ends_sentence = bool(
            re.search(r'[.!?:;}]$', prev_trimmed)
        )

        if (
            is_table
            or prev_is_table
            or is_code
            or prev_is_code
            or is_heading
            or is_bullet
            or is_page_tag
            or prev_is_page_tag
            or prev_ends_sentence
        ):

            merged.append(line)

        else:

            merged[-1] = prev + " " + trimmed

    return merged


# =========================================================
# CHUNK CREATION
# =========================================================

def make_chunks_from_pages(clean_filename, page_texts_dict):

    all_lines = []

    for page_num in sorted(page_texts_dict.keys()):

        all_lines.append(
            f"--- [Page {page_num}] ---"
        )

        all_lines.extend(
            clean_pdf_lines(
                page_texts_dict[page_num].splitlines()
            )
        )

    chunks = []

    current_lines = []
    current_len = 0
    brace_depth = 0

    topic_break_pat = re.compile(
        r'^(Unit\s+\d+|UNIT\s+[IVX]+|\d+\.\d+[:\.\)]\s+|Simple C Program|C Program|Program\s*:|Code\s*:|Case\s+[Ss]tudy\s+\d+)',
        re.IGNORECASE
    )

    qbank_pat = re.compile(
        r'^Question Bank',
        re.IGNORECASE
    )

    for line in all_lines:

        trimmed = line.strip()

        is_qbank_start = bool(
            qbank_pat.match(trimmed)
        )

        is_new_topic = bool(
            topic_break_pat.match(trimmed)
        )

        if is_qbank_start and current_len >= 150 and brace_depth <= 0:

            chunks.append(
                f"[{clean_filename}]~NL~"
                + "~NL~".join(current_lines)
            )

            current_lines = []
            current_len = 0

        elif current_len >= 1000 and is_new_topic and brace_depth <= 0:

            chunks.append(
                f"[{clean_filename}]~NL~"
                + "~NL~".join(current_lines)
            )

            current_lines = []
            current_len = 0

        current_lines.append(line)

        current_len += len(line) + 4

        brace_depth += line.count("{") - line.count("}")

        if current_len >= 2400 and brace_depth <= 0:

            chunks.append(
                f"[{clean_filename}]~NL~"
                + "~NL~".join(current_lines)
            )

            current_lines = []
            current_len = 0

    if current_lines:

        chunks.append(
            f"[{clean_filename}]~NL~"
            + "~NL~".join(current_lines)
        )

    return chunks


# =========================================================
# INITIAL INDEX BUILD
# =========================================================

rebuild_vectors()


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return render_template("index.html")


# =========================================================
# SOURCES
# =========================================================

@app.route("/sources", methods=["GET"])
def sources():

    return jsonify({
        "sources": get_indexed_sources()
    })


# =========================================================
# OCR PROGRESS
# =========================================================

@app.route("/upload_progress", methods=["GET"])
def upload_progress():

    return jsonify(ocr_progress)


# =========================================================
# DELETE SOURCE
# =========================================================

@app.route("/delete_source", methods=["POST"])
def delete_source():

    data = request.get_json(silent=True) or {}

    source_name = data.get("name", "").strip()

    if not source_name:

        return jsonify({
            "error": "Missing source name"
        }), 400

    prefix = f"[{source_name}]"

    with index_lock:

        if os.path.exists(NOTES_FILE):

            with open(NOTES_FILE, "r", encoding="utf-8") as f:

                kept = [
                    line.strip()
                    for line in f
                    if line.strip()
                    and not line.strip().startswith(prefix)
                ]

            with open(NOTES_FILE, "w", encoding="utf-8") as f:

                f.write("\n".join(kept))

    total_count = rebuild_vectors()

    return jsonify({
        "total": total_count,
        "sources": get_indexed_sources()
    })


# =========================================================
# SEARCH
# =========================================================

@app.route("/search", methods=["POST"])
def search():

    data = request.get_json(silent=True) or {}

    query = data.get("query", "").strip()

    if not query:

        return jsonify({
            "error": "Empty query"
        }), 400

    try:

        with index_lock:

            clean_query = normalize_words(query)

            q_tfidf = vectorizer.transform([
                clean_query
            ])

            if svd is not None:

                q_vec = normalize(
                    svd.transform(q_tfidf)
                )[0]

            else:

                q_vec = normalize(
                    q_tfidf.toarray()
                )[0]

            with open(QUERY_FILE, "w", encoding="utf-8") as f:

                f.write(
                    " ".join(
                        f"{val:.6f}" for val in q_vec
                    )
                )

            result = subprocess.run(
                [CPP_BINARY],
                cwd=DATA_DIR,
                capture_output=True,
                text=True,
                timeout=30
            )

        if result.returncode != 0:

            return jsonify({
                "error": "C++ search engine failed",
                "details": result.stderr[-1000:]
            }), 500

        if not result.stdout.strip():

            return jsonify({
                "error": "Search engine returned empty output",
                "details": result.stderr[-1000:]
            }), 500

        parsed = json.loads(result.stdout.strip())

        q_lower = query.lower()

        wants_questions = any(
            w in q_lower
            for w in (
                "question bank",
                "exam",
                "marks",
                "btl",
                "q.1",
                "q.2"
            )
        )

        is_definition_query = any(
            q_lower.startswith(p)
            for p in (
                "what is",
                "what are",
                "define",
                "explain",
                "introduction"
            )
        )

        unique_matches = []
        seen_texts = set()

        for m in parsed.get("matches", []):

            txt = m.get("text", "")

            if not txt or txt in seen_texts:
                continue

            seen_texts.add(txt)

            score = m.get("score", 0)

            low_txt = txt.lower().replace(
                "liked list",
                "linked list"
            )

            is_qbank = (
                "Question Bank" in txt
                or (
                    "Q. No." in txt
                    and "Marks" in txt
                )
                or len(
                    re.findall(r'\bQ\.\d+\b', txt)
                ) >= 3
            )

            if is_qbank and not wants_questions:

                score -= 35

            if is_definition_query:

                if (
                    "--- [page 1] ---" in low_txt
                    or "--- [page 2] ---" in low_txt
                ):

                    score += 10

                if any(
                    k in low_txt
                    for k in (
                        "introduction",
                        "definition",
                        "is a device",
                        "converts analog",
                        "converts digital",
                        "overview"
                    )
                ):

                    score += 8

            core_terms = [
                w for w in re.findall(r'[a-z]{3,}', q_lower)
                if w not in (
                    "code",
                    "complete",
                    "program",
                    "what",
                    "the",
                    "for",
                    "with",
                    "using"
                )
            ]

            if core_terms and all(
                term in low_txt
                for term in core_terms
            ):

                score += 12

            if (
                "singly" in q_lower
                and "doubly" not in q_lower
                and "doubly linked list" in low_txt
            ):

                score -= 12

            m["_sort_score"] = score

            unique_matches.append(m)

        unique_matches.sort(
            key=lambda x: x["_sort_score"],
            reverse=True
        )

        for idx, m in enumerate(
            unique_matches,
            start=1
        ):

            m["rank"] = idx

            m.pop("_sort_score", None)

        parsed["matches"] = unique_matches

        return jsonify(parsed)

    except subprocess.TimeoutExpired:

        return jsonify({
            "error": "Search timed out"
        }), 504

    except Exception as e:

        return jsonify({
            "error": "Search failed",
            "details": str(e)
        }), 500


# =========================================================
# ADD MANUAL NOTE
# =========================================================

@app.route("/add_note", methods=["POST"])
def add_note():

    data = request.get_json(silent=True) or {}

    new_note = data.get("note", "").strip()

    if new_note:

        formatted = new_note.replace(
            "\n",
            "~NL~"
        )

        with index_lock:

            with open(NOTES_FILE, "a", encoding="utf-8") as f:

                f.write(
                    "\n[Manual_Note]~NL~" + formatted
                )

        count = rebuild_vectors()

        return jsonify({
            "status": "added",
            "total": count,
            "sources": get_indexed_sources()
        })

    return jsonify({
        "error": "Empty note"
    }), 400


# =========================================================
# SAMPLE DSA NOTES
# =========================================================

@app.route("/load_sample", methods=["POST"])
def load_sample():

    samples = [

        "[Sample_DSA_Notes.pdf]~NL~--- [Page 1] ---~NL~Complete C Program: Create and Display a Singly Linked List~NL~#include <stdio.h>~NL~#include <stdlib.h>~NL~struct node { int data; struct node *next; };~NL~int main() {~NL~    struct node *head = malloc(sizeof(struct node));~NL~    struct node *second = malloc(sizeof(struct node));~NL~    head->data = 10; head->next = second;~NL~    second->data = 20; second->next = NULL;~NL~    struct node *temp = head;~NL~    while (temp != NULL) { printf(\"%d -> \", temp->data); temp = temp->next; }~NL~    printf(\"NULL\\n\");~NL~    free(head); free(second);~NL~    return 0;~NL~}",

        "[Sample_DSA_Notes.pdf]~NL~--- [Page 2] ---~NL~Circular Ring Buffer in UART Embedded Systems:~NL~A circular buffer is a fixed-size data structure where the end wraps around to connect directly to the first element. Used in UART serial communication to buffer incoming sensor data from Bluetooth, DHT11 temperature sensors, and GSR modules without losing bytes.",

        "[Sample_DSA_Notes.pdf]~NL~--- [Page 3] ---~NL~Quick Sort Partition Algorithm:~NL~QUICK_SORT(A, low, high): Pick the last element as pivot, partition the array so elements smaller than pivot move left and larger elements move right, then recursively sort both sub-arrays. Average time complexity: O(N log N)."

    ]

    with index_lock:

        with open(NOTES_FILE, "a", encoding="utf-8") as f:

            for s in samples:

                f.write("\n" + s)

    count = rebuild_vectors()

    return jsonify({
        "total": count,
        "sources": get_indexed_sources()
    })


# =========================================================
# BROWSER OCR TEXT INDEXING
# =========================================================

@app.route("/index_text", methods=["POST"])
def index_text():

    try:

        data = request.get_json(silent=True) or {}

        raw_filename = data.get(
            "filename",
            "Uploaded_Notes.pdf"
        )

        pages_dict = data.get("pages", {})

        is_first_batch = data.get(
            "is_first_batch",
            True
        )

        if not pages_dict:

            return jsonify({
                "error": "No extracted text received"
            }), 400

        clean_filename = re.sub(
            r'[^A-Za-z0-9._-]',
            '_',
            raw_filename
        )

        page_texts_int = {
            int(k): str(v)
            for k, v in pages_dict.items()
            if str(v).strip()
        }

        chunks = make_chunks_from_pages(
            clean_filename,
            page_texts_int
        )

        if not chunks:

            return jsonify({
                "error": "No readable text found in pages"
            }), 400

        prefix = f"[{clean_filename}]"

        with index_lock:

            existing = []

            if os.path.exists(NOTES_FILE):

                with open(NOTES_FILE, "r", encoding="utf-8") as f:

                    if is_first_batch:

                        existing = [
                            l.strip()
                            for l in f
                            if l.strip()
                            and not l.strip().startswith(prefix)
                        ]

                    else:

                        existing = [
                            l.strip()
                            for l in f
                            if l.strip()
                        ]

            with open(NOTES_FILE, "w", encoding="utf-8") as f:

                f.write(
                    "\n".join(existing + chunks)
                )

        total_count = rebuild_vectors()

        return jsonify({
            "added_chunks": len(chunks),
            "total": total_count,
            "sources": get_indexed_sources()
        })

    except Exception as e:

        gc.collect()

        return jsonify({
            "error": f"Indexing failed: {str(e)}"
        }), 500


# =========================================================
# PDF UPLOAD AND SERVER-SIDE OCR
# =========================================================

@app.route("/upload_pdf", methods=["POST"])
def upload_pdf():

    global ocr_progress

    temp_pdf_path = None
    doc = None

    try:

        if "pdf_file" not in request.files:

            return jsonify({
                "error": "No file uploaded"
            }), 400

        file = request.files["pdf_file"]

        if (
            not file.filename
            or not file.filename.lower().endswith(".pdf")
        ):

            return jsonify({
                "error": "Please upload a valid .pdf file"
            }), 400

        clean_filename = re.sub(
            r'[^A-Za-z0-9._-]',
            '_',
            file.filename
        )

        fd, temp_pdf_path = tempfile.mkstemp(
            suffix=".pdf",
            dir=DATA_DIR
        )

        os.close(fd)

        file.save(temp_pdf_path)

        doc = fitz.open(temp_pdf_path)

        total_pages = len(doc)

        ocr_progress = {
            "active": True,
            "done": 0,
            "total": total_pages
        }

        final_page_texts = {}

        scanned_page_nums = []

        text_pages_count = 0

        for page_num, page in enumerate(
            doc,
            start=1
        ):

            text = extract_page_structured(page)

            if len(text) >= 40:

                text_pages_count += 1

                final_page_texts[page_num] = text

            else:

                scanned_page_nums.append(page_num)

            ocr_progress["done"] = page_num

        is_scanned_pdf = (
            text_pages_count / max(total_pages, 1)
        ) < 0.20

        if is_scanned_pdf and scanned_page_nums:

            ocr_progress = {
                "active": True,
                "done": 0,
                "total": len(scanned_page_nums)
            }

            for pnum in scanned_page_nums:

                pix = doc[pnum - 1].get_pixmap(
                    dpi=95,
                    colorspace=fitz.csGRAY
                )

                img = Image.open(
                    io.BytesIO(
                        pix.tobytes("png")
                    )
                )

                del pix

                ocr_text = pytesseract.image_to_string(
                    img,
                    config="--oem 1 --psm 6 -c tessedit_do_invert=0"
                )

                img.close()

                if ocr_text.strip():

                    final_page_texts[pnum] = ocr_text

                ocr_progress["done"] += 1

                gc.collect()

        doc.close()
        doc = None

        gc.collect()

        ocr_progress["active"] = False

        chunks = make_chunks_from_pages(
            clean_filename,
            final_page_texts
        )

        if not chunks:

            return jsonify({
                "error": "Could not extract text or handwriting from PDF"
            }), 400

        prefix = f"[{clean_filename}]"

        with index_lock:

            existing = []

            if os.path.exists(NOTES_FILE):

                with open(NOTES_FILE, "r", encoding="utf-8") as f:

                    existing = [
                        l.strip()
                        for l in f
                        if l.strip()
                        and not l.strip().startswith(prefix)
                    ]

            with open(NOTES_FILE, "w", encoding="utf-8") as f:

                f.write(
                    "\n".join(existing + chunks)
                )

        total_count = rebuild_vectors()

        return jsonify({
            "added_chunks": len(chunks),
            "total": total_count,
            "sources": get_indexed_sources()
        })

    except Exception as e:

        ocr_progress["active"] = False

        gc.collect()

        return jsonify({
            "error": f"PDF processing failed: {str(e)}"
        }), 500

    finally:

        if doc is not None:
            doc.close()

        if (
            temp_pdf_path
            and os.path.exists(temp_pdf_path)
        ):

            os.remove(temp_pdf_path)

        gc.collect()


# =========================================================
# CLEAR ALL NOTES
# =========================================================

@app.route("/clear", methods=["POST"])
def clear_notes():

    with index_lock:

        with open(NOTES_FILE, "w", encoding="utf-8") as f:

            f.write(
                "[System_Guide]~NL~Vault cleared! "
                "Upload a PDF or load Sample DSA Notes to begin."
            )

    total_count = rebuild_vectors()

    return jsonify({
        "total": total_count,
        "sources": get_indexed_sources()
    })


# =========================================================
# APPLICATION ENTRY POINT
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=7860,
        debug=False
    )
