# Data-collection service (+ Chromium for browser-based sites). Build from the repo root:
#   docker build -f docker/collector/Dockerfile -t jobmatcher-collector .
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CHROME_BIN=/usr/bin/chromium CHROMEDRIVER=/usr/bin/chromedriver \
    JOBMATCHER_LEGACY_DIR=/app/seed \
    HOME=/tmp
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium chromium-driver fonts-liberation \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements/common.txt requirements/collector.txt requirements/
RUN pip install -r requirements/collector.txt

COPY jobmatcher/ jobmatcher/
# the 2023 dataset, used once by `import --if-empty` to seed an empty database
COPY ["Save Data/", "/app/seed/"]
RUN useradd -m -u 1000 app
USER app

EXPOSE 9100
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:9100/metrics').status!=200)"
CMD ["python", "-m", "jobmatcher", "-v", "collect"]
