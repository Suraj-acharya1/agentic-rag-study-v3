FROM python:3.11-slim

WORKDIR /app

# Install minimal runtime dependency for ONNX / PyMuPDF wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# Create writable runtime directories for Hugging Face Spaces (handles non-root UIDs cleanly)
RUN mkdir -p /tmp/data /tmp/fastembed_cache \
    && chmod -R 777 /tmp/data /tmp/fastembed_cache

ENV FASTEMBED_CACHE_PATH=/tmp/fastembed_cache \
    DATA_DIR=/tmp/data \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips=*"]
