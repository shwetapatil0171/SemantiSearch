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
import difflib

import fitz
import pytesseract

from PIL import Image
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

CPP_BINARY = os.path.abspath(
    ".\\semantisearch.exe" if os.name == "nt" else "./semantisearch"
)

if os.path.isdir("/data") and os.access("/data", os.W_OK):
    DATA_DIR = "/data"
else:
    DATA_DIR = os.path.join(
        tempfile.gettempdir(), "semantisearch_data"
    )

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

def normalize_words(text, vocabulary=None):

    text = text.lower()
    text = text.replace("~nl~", " ")
    text = text.replace("~sp~", " ")

    replacements = {
        "liked list": "linked list",
        "progarm": "program",
        "elment": "element",
        "inverselapalce": "inverse laplace",
        "inverselaplace": "inverse laplace",
        "lapalce": "laplace",
        "kirchoff": "kirchhoff"
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Handle common concatenated mathematical queries.
    text = re.sub(
        r"inverselaplace",
        "inverse laplace",
        text
    )

    text = re.sub(
        r"\ba\s*/\s*d\b|\ba\s+d\b",
        "ad adc analog to digital",
        text
    )

    text = re.sub(
        r"\bd\s*/\s*a\b|\bd\s+a\b",
        "da dac digital to analog",
        text
    )

    # Add coding context for programming queries.
    if any(tok in text for tok in (
        "#include",
        "int main",
        "void ",
        "struct ",
        "malloc("
    )):
        text += " code program implementation c program"

    # Optional fuzzy vocabulary correction.
    if vocabulary:
        words = text.split()
        corrected = []

        for word in words:
            if len(word) >= 5 and word not in vocabulary:
                matches = difflib.get_close_matches(
                    word,
                    vocabulary,
                    n=1,
                    cutoff=0.82
                )

                if matches:
                    word = matches[0]

            corrected.append(word)

        text = " ".join(corrected)

    return re.sub(r"(ing|ed|es|e|s)\b", "", text)


# =========================================================
# VECTOR INDEX
# =========================================================

def rebuild_vectors():

    global vectorizer, svd

    with index_lock:

        if not os.path.exists(NOTES_FILE):
            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                f.write(
                    "[System_Guide]~NL~Welcome to SemantiSearch! "
                    "Upload a PDF or load Sample DSA Notes."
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
                "[System_Guide]~NL~Vault is empty! "
                "Upload a PDF or add a note to begin."
            ]

            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                f.write(notes[0])

        clean_notes = [
            normalize_words(n) for n in notes
        ]

        # Prevent empty-vocabulary errors.
        safe_notes = []

        for note in clean_notes:
            if not note.strip():
                note = "searchable document content"

            safe_notes.append(note)

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=2500,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b"
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(safe_notes)

        except ValueError:
            safe_notes = [
                note + " searchable document content"
                for note in safe_notes
            ]

            vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=2500,
                ngram_range=(1, 2),
                sublinear_tf=True
            )

            tfidf_matrix = vectorizer.fit_transform(safe_notes)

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

        "\uf0a3": "≤",
        "\uf0b3": "≥",
        "\uf0b9": "≠",

        "\uf0a5": "∞",
        "\uf0b7": "·"
    }

    for old, new in replacements.items():
        txt = txt.replace(old, new)

    return txt


# =========================================================
# IMPROVED PDF EXTRACTION
# =========================================================

def extract_page_structured(page):
    """
    Extract text using PyMuPDF's block, line and span information.

    Preserves:
    - Paragraph separation
    - Text line structure
    - Horizontal spacing
    - Superscript information where available
    - Subscript information where detectable
    - Mathematical symbols where PDF encoding permits
    """

    data = page.get_text("dict", sort=True)

    output_blocks = []

    for block in data.get("blocks", []):

        if block.get("type", 0) != 0:
            continue

        block_lines = []

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            if not spans:
                continue

            line_bbox = line.get(
                "bbox",
                [0, 0, 0, 0]
            )

            line_y = line_bbox[1]

            valid_sizes = [
                s.get("size", 10)
                for s in spans
                if s.get("text", "").strip()
            ]

            if not valid_sizes:
                continue

            normal_size = sorted(valid_sizes)[
                len(valid_sizes) // 2
            ]

            parts = []
            previous_x = None

            for span in spans:

                text = fix_math_chars(
                    span.get("text", "")
                )

                text = text.replace("\u00a0", " ").strip()

                if not text:
                    continue

                bbox = span.get(
                    "bbox",
                    [0, 0, 0, 0]
                )

                x0, y0, x1, y1 = bbox

                size = span.get("size", normal_size)
                flags = span.get("flags", 0)

                # Preserve horizontal spacing.
                if previous_x is not None:

                    gap = x0 - previous_x

                    if gap > max(2, normal_size * 0.18):
                        parts.append(" ")

                # Detect superscript using PyMuPDF font flags.
                is_superscript = bool(flags & 1)

                # Detect smaller text positioned lower.
                is_subscript = (
                    size < normal_size * 0.85
                    and y0 > line_y + normal_size * 0.45
                )

                if is_superscript:

                    parts.append(
                        "^{" + text + "}"
                    )

                elif is_subscript:

                    parts.append(
                        "_{" + text + "}"
                    )

                else:

                    parts.append(text)

                previous_x = x1

            extracted_line = "".join(parts).strip()

            if extracted_line:
                block_lines.append(extracted_line)

        if block_lines:
            output_blocks.append(
                "\n".join(block_lines)
            )

    result = "\n\n".join(output_blocks)

    return fix_math_chars(result).strip()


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

            s = re.sub(
                r'\s+',
                ' ',
                line
            ).strip()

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

        is_code = bool(
            code_line_pat.match(trimmed)
        )

        prev_is_code = bool(
            code_line_pat.match(prev_trimmed)
        )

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

        is_page_tag = trimmed.startswith(
            "--- [Page "
        )

        prev_is_page_tag = prev_trimmed.startswith(
            "--- [Page "
        )

        prev_ends_sentence = bool(
            re.search(
                r'[.!?:;\}]$',
                prev_trimmed
            )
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
# TEXT CHUNKING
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

        if (
            is_qbank_start
            and current_len >= 150
            and brace_depth <= 0
        ):

            chunks.append(
                f"[{clean_filename}]~NL~"
                + "~NL~".join(current_lines)
            )

            current_lines = []
            current_len = 0

        elif (
            current_len >= 1000
            and is_new_topic
            and brace_depth <= 0
        ):

            chunks.append(
                f"[{clean_filename}]~NL~"
                + "~NL~".join(current_lines)
            )

            current_lines = []
            current_len = 0

        current_lines.append(line)

        current_len += len(line) + 4

        brace_depth += (
            line.count("{") - line.count("}")
        )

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
# INITIALIZE INDEX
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

            with open(
                NOTES_FILE,
                "r",
                encoding="utf-8"
            ) as f:

                kept = [
                    line.strip()
                    for line in f
                    if line.strip()
                    and not line.strip().startswith(prefix)
                ]

            with open(
                NOTES_FILE,
                "w",
                encoding="utf-8"
            ) as f:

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

            clean_query = normalize_words(
                query,
                set(vectorizer.get_feature_names_out())
            )

            q_tfidf = vectorizer.transform([
                clean_query
            ])

            if q_tfidf.nnz == 0:

                return jsonify({
                    "error": "No matching terms found. Try different keywords."
                }), 200

            if svd is not None:

                q_vec = normalize(
                    svd.transform(q_tfidf)
                )[0]

            else:

                q_vec = normalize(
                    q_tfidf.toarray()
                )[0]

            with open(
                QUERY_FILE,
                "w",
                encoding="utf-8"
            ) as f:

                f.write(
                    " ".join(
                        f"{val:.6f}"
                        for val in q_vec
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
                "details": result.stderr[:1000]
            }), 500

        if not result.stdout.strip():

            return jsonify({
                "error": "C++ search engine returned empty output"
            }), 500

        parsed = json.loads(
            result.stdout.strip()
        )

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
                    re.findall(r"\bQ\.\d+\b", txt)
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
                w for w in re.findall(
                    r"[a-z]{3,}",
                    q_lower
                )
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
            "error": "Search timed out. Please try again."
        }), 500

    except json.JSONDecodeError:

        return jsonify({
            "error": "Invalid response from C++ search engine"
        }), 500

    except Exception as e:

        return jsonify({
            "error": f"Search failed: {str(e)}"
        }), 500


# =========================================================
# ADD NOTE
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

            with open(
                NOTES_FILE,
                "a",
                encoding="utf-8"
            ) as f:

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
# LOAD SAMPLE
# =========================================================

@app.route("/load_sample", methods=["POST"])
def load_sample():

    samples = [

        "[Sample_DSA_Notes.pdf]~NL~--- [Page 1] ---~NL~Complete C Program: Create and Display a Singly Linked List~NL~#include <stdio.h>~NL~#include <stdlib.h>~NL~struct node { int data; struct node *next; };~NL~int main() {~NL~    struct node *head = malloc(sizeof(struct node));~NL~    struct node *second = malloc(sizeof(struct node));~NL~    head->data = 10; head->next = second;~NL~    second->data = 20; second->next = NULL;~NL~    struct node *temp = head;~NL~    while (temp != NULL) { printf(\"%d -> \", temp->data); temp = temp->next; }~NL~    printf(\"NULL\\n\");~NL~    free(head); free(second);~NL~    return 0;~NL~}",

        "[Sample_DSA_Notes.pdf]~NL~--- [Page 2] ---~NL~Circular Ring Buffer in UART Embedded Systems:~NL~A circular buffer is a fixed-size data structure where the end wraps around to connect directly to the first element. Used in UART serial communication to buffer incoming sensor data from Bluetooth, DHT11 temperature sensors, and GSR modules without losing bytes.",

        "[Sample_DSA_Notes.pdf]~NL~--- [Page 3] ---~NL~Quick Sort Partition Algorithm:~NL~QUICK_SORT(A, low, high): Pick the last element as pivot, partition the array so elements smaller than pivot move left and larger elements move right, then recursively sort both sub-arrays. Average time complexity: O(N log N)."

    ]

    with index_lock:

        with open(
            NOTES_FILE,
            "a",
            encoding="utf-8"
        ) as f:

            for s in samples:
                f.write("\n" + s)

    count = rebuild_vectors()

    return jsonify({
        "total": count,
        "sources": get_indexed_sources()
    })


# =========================================================
# INDEX OCR TEXT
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
            r"[^A-Za-z0-9._-]",
            "_",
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

                with open(
                    NOTES_FILE,
                    "r",
                    encoding="utf-8"
                ) as f:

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

            with open(
                NOTES_FILE,
                "w",
                encoding="utf-8"
            ) as f:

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
# PDF UPLOAD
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
            r"[^A-Za-z0-9._-]",
            "_",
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

        # First attempt normal text extraction.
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

        # OCR scanned PDFs.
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

        ocr_progress["active"] = False

        chunks = make_chunks_from_pages(
            clean_filename,
            final_page_texts
        )

        if not chunks:

            return jsonify({
                "error": "Could not extract text from PDF"
            }), 400

        prefix = f"[{clean_filename}]"

        with index_lock:

            existing = []

            if os.path.exists(NOTES_FILE):

                with open(
                    NOTES_FILE,
                    "r",
                    encoding="utf-8"
                ) as f:

                    existing = [
                        l.strip()
                        for l in f
                        if l.strip()
                        and not l.strip().startswith(prefix)
                    ]

            with open(
                NOTES_FILE,
                "w",
                encoding="utf-8"
            ) as f:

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
# CLEAR VAULT
# =========================================================

@app.route("/clear", methods=["POST"])
def clear_notes():

    with index_lock:

        with open(
            NOTES_FILE,
            "w",
            encoding="utf-8"
        ) as f:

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
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=7860,
        debug=False
    )
