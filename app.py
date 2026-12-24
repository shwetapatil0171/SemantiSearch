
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
