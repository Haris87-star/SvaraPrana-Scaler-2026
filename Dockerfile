FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    SVARAPRANA_DB_PATH=/app/data/svarapraana.db \
    SVARAPRANA_MODEL_CACHE_DIR=/app/model_cache \
    SVARAPRANA_TTS_PROVIDER=local_offline \
    SVARAPRANA_WHISPER_MODEL=small \
    SVARAPRANA_KOKORO_VARIANT=quantized \
    SVARAPRANA_SARVAM_ENABLED=false \
    SVARAPRANA_PUBLIC_DEPLOY=false

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py main.py manifest.json service-worker.js index.html favicon.png ./
COPY assets ./assets
COPY public ./public
COPY scripts ./scripts
COPY dsp ./dsp
COPY storage ./storage
COPY voice ./voice
COPY telephony ./telephony
COPY security ./security

RUN mkdir -p /app/data /app/model_cache /app/data-demo /app/model_cache-demo

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/system/health', timeout=3)" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
