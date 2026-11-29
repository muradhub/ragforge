FROM python:3.11-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# CPU-only torch keeps the image small
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY ragforge ./ragforge
RUN pip install ".[ml,claude]"

COPY data/demo ./data/demo
# Build the demo index at image build time (downloads the embedding model once)
RUN ragforge ingest data/demo --index /app/index

ENV RAGFORGE_INDEX=/app/index
EXPOSE 8000
CMD ["uvicorn", "ragforge.api:app", "--host", "0.0.0.0", "--port", "8000"]
