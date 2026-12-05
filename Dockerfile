# ContractLens API
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src ./src
COPY experiments/evaluation ./experiments/evaluation
COPY scripts ./scripts
COPY Data/raw ./Data/raw
# Parse the built-in corpus at build time so containers start in seconds.
RUN CONTRACTLENS_CACHE_DIR=/app/Data/cache python scripts/build_parse_cache.py
RUN useradd --create-home --uid 10001 app && mkdir -p /app/Data/uploads && chown -R app /app/Data
USER app
# Everything that must outlive the container (uploaded PDFs, their parse and embedding
# caches, the corpus manifest) lives here. Mount persistent storage at this path.
VOLUME ["/app/Data/uploads"]
ENV CONTRACTLENS_ENV=production CONTRACTLENS_DATA_DIR=/app/Data PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/healthz',timeout=4)"
CMD ["sh", "-c", "uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers"]
