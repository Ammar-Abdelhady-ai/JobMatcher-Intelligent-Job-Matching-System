# Matching service: FastAPI + MiniLM. Build from the repo root:
#   docker build -f docker/api/Dockerfile -t jobmatcher-api .
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models
WORKDIR /app

# CPU-only torch is ~10x smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements/common.txt requirements/api.txt requirements/
RUN pip install -r requirements/api.txt
# bake the embedding model into the image so the container starts without downloading it
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

# the model is baked in above; never call the Hugging Face Hub at runtime
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY jobmatcher/ jobmatcher/
RUN useradd -m -u 1000 app && mkdir -p /app/data/.cache && chown -R app /app/data /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/ready').status!=200)"
CMD ["uvicorn", "jobmatcher.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
