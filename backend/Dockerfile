FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download the lightweight ONNX embedding model & build ChromaDB index at image build time
RUN python -c "from app.services.embeddings import get_embedding_service; get_embedding_service().embed_query('warmup')" \
 && python scripts/ingest.py

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
