FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 FASTEMBED_CACHE_PATH=/opt/models
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so first request isn't a 130 MB download
# (and so the container works in egress-restricted environments).
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY app ./app
COPY static ./static
RUN useradd -r -u 10001 app && chown -R app /opt/models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/healthz')" || exit 1
# One worker on purpose: sessions are in-process memory (see README -> productionising).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
