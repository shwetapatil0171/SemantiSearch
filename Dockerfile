FROM python:3.11-slim

# Install C++ compiler (g++)
RUN apt-get update && apt-get install -y g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files & compile the C++ K-D Tree engine
COPY . .
RUN g++ -O3 main.cpp kdtree.cpp -o semantisearch

# Expose Hugging Face Spaces default port
EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--timeout", "120", "app:app"]
