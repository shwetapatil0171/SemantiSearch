FROM python:3.11-slim

# Install C++ compiler (g++) and Tesseract OCR for scanned/handwritten PDFs
RUN apt-get update && apt-get install -y \
    g++ \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN g++ -O3 main.cpp kdtree.cpp -o semantisearch

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --timeout 180 app:app"]

