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
        "\uf0b7": "·",
        "\uf0a2": "′",
        "\uf0f2": "∫",
        "\uf0d7": "·"
    }

    for old, new in replacements.items():
        txt = txt.replace(old, new)

    return txt


# =========================================================
# IMPROVED PDF EXTRACTION
# =========================================================

def extract_page_structured(page):
    """Rebuild text rows from word coordinates to retain equation layout."""

    words = page.get_text("words", sort=True)

    if not words:
        return ""

    items = []

    for word in words:
        x0, y0, x1, y1, value = word[:5]

        value = fix_math_chars(
            str(value)
        ).replace("\u00a0", " ").strip()

        if value:
            items.append({
                "x0": float(x0),
                "x1": float(x1),
                "cy": (float(y0) + float(y1)) / 2.0,
                "text": value
            })

    # Group words sharing approximately the same vertical baseline.
    items.sort(
        key=lambda item: (item["cy"], item["x0"])
    )

    rows = []

    for item in items:

        best_row = None
        best_distance = None

        for row in rows[-4:]:

            distance = abs(
                item["cy"] - row["cy"]
            )

            if (
                distance <= 3.6
                and (
                    best_distance is None
                    or distance < best_distance
                )
            ):
                best_row = row
                best_distance = distance

        if best_row is None:

            rows.append({
                "cy": item["cy"],
                "items": [item]
            })

        else:

            best_row["items"].append(item)

            best_row["cy"] = sum(
                x["cy"] for x in best_row["items"]
            ) / len(best_row["items"])

    output = []

    for row in rows:

        row_items = sorted(
            row["items"],
            key=lambda item: item["x0"]
        )

        parts = []
        previous_x1 = None

        for item in row_items:

            if previous_x1 is not None:

                gap = item["x0"] - previous_x1

                if gap > 2.2:
                    parts.append(" ")

                elif (
                    gap > 0.35
                    and parts
                    and parts[-1]
                    and parts[-1][-1:].isalpha()
                    and item["text"][:1].isalpha()
                ):
                    parts.append(" ")

            parts.append(item["text"])
            previous_x1 = item["x1"]

        line = re.sub(
            r"[ \t]+",
            " ",
            "".join(parts)
        ).strip()

        if line:
            output.append(line)

    return fix_math_chars(
        "\n".join(output)
    ).strip()


# =========================================================
# PDF LINE CLEANING
# =========================================================

def _is_math_layout_line(line):

    if not line or not line.strip():
        return False

    if any(
        "\uf000" <= ch <= "\uf8ff"
        for ch in line
    ):
        return True

    if re.search(
        r"[=+×÷∫√≤≥≠∞∑∏∂′^_]",
        line
    ):
        return True

    return bool(
        re.search(
            r"\b[A-Za-z]\s*(?:\+|-|=|\*|/|\^)|\b(?:sin|cos|tan|log|lim)\b",
            line,
            re.IGNORECASE
        )
    )


def clean_pdf_lines(raw_lines):

    noise_patterns = [
        r'^Data structures and Algorithms\s*$',
        r'^Applied Physics\s*\(.*\)\s*$',
        r'^Case Study on A\s*/?\s*D and D\s*/?\s*A Converters\s*$',
        r'^[SF]\.Y\.?\s*B\.?\s*Tech.*Page No\.\s*\d+.*$',
        r'^Page\s*\d+(\s*of\s*\d+)?$',
        r'^\d{3}\s+Sathyabama University$',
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
            re.match(
                pat,
                s.strip(),
                re.IGNORECASE
            )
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

        is_math_line = _is_math_layout_line(trimmed)
        prev_is_math_line = _is_math_layout_line(prev_trimmed)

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
            or is_math_line
            or prev_is_math_line
        ):
            merged.append(line)

        else:
            merged[-1] = prev + " " + trimmed

    return merged
