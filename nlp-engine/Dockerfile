FROM python:3.11-slim

ARG INSTALL_TOKENIZER=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    DATA_DIR=/app/data \
    MODELS_DIR=/app/models

WORKDIR /app

COPY nlp-engine/requirements.txt nlp-engine/requirements-tokenizer.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    if [ "$INSTALL_TOKENIZER" = "true" ]; then \
      pip install -r requirements-tokenizer.txt && \
      mkdir -p /app/.cache/huggingface && \
      python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('indolem/indobert-base-uncased')"; \
    fi

COPY nlp-engine/ ./

RUN useradd -m -u 10001 appuser && \
    mkdir -p /app/data/raw_corpus /app/data/sample_templates /app/models /app/.cache/huggingface && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Single worker intentionally shares in-memory model cache & training state to keep VPS RAM minimal.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
