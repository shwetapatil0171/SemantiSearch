def extract_page_structured(page):
    """
    Extract PDF text while preserving:
    - Original text block and line boundaries
    - Mathematical operators and symbols
    - Superscripts and subscripts where detectable
    - Horizontal spacing between separate expressions
    """

    data = page.get_text("dict", sort=True)
    output = []

    def clean_text(text):
        text = fix_math_chars(text)

        replacements = {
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
            "\u03c9": "ω",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        return text

    def is_superscript(span, base_span):
        if not base_span:
            return False

        base_size = base_span.get("size", 0)
        size = span.get("size", 0)

        base_y = (base_span["bbox"][1] + base_span["bbox"][3]) / 2
        y = (span["bbox"][1] + span["bbox"][3]) / 2

        return (
            size < base_size * 0.85
            and y < base_y - base_size * 0.15
        )

    def is_subscript(span, base_span):
        if not base_span:
            return False

        base_size = base_span.get("size", 0)
        size = span.get("size", 0)

        base_y = (base_span["bbox"][1] + base_span["bbox"][3]) / 2
        y = (span["bbox"][1] + span["bbox"][3]) / 2

        return (
            size < base_size * 0.85
            and y > base_y + base_size * 0.15
        )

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

                raw = clean_text(span.get("text", ""))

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

                    if is_superscript(span, base_span):
                        line_text.append("^{")
                        line_text.append(raw)
                        line_text.append("}")
                        previous_span = span
                        continue

                    if is_subscript(span, base_span):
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

        # Keep separate PDF text blocks separate.
        output.append("")

    text = "\n".join(output)

    # Remove excessive blank lines without flattening equations.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
