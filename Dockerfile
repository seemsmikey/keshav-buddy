FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py config.py embeddings.py ingest.py prepare_docs.py rag.py ./
COPY knowledge_base ./knowledge_base
COPY data ./data
COPY static ./static

EXPOSE 5000

CMD ["python", "app.py"]
