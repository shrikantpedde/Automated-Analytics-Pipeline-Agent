FROM node:24-alpine AS frontend-build

WORKDIR /workspace/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_API_URL=
ENV VITE_API_URL=${VITE_API_URL}
RUN npm run build

FROM caddy:2-alpine AS caddy-runtime

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    DUCKDB_TEMP_DIRECTORY=/app/work/duckdb_tmp

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        libgomp1 libfreetype6 libpng16-16 libglib2.0-0 libxrender1 libxext6 libsm6 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY . ./
COPY --from=frontend-build /workspace/frontend/dist ./frontend/dist
COPY --from=caddy-runtime /usr/bin/caddy /usr/local/bin/caddy
RUN groupadd --system datapilot \
    && useradd --system --gid datapilot --home-dir /app --shell /usr/sbin/nologin datapilot \
    && mkdir -p /app/outputs /app/work/duckdb_tmp /app/work/web_uploads /app/work/excel_cache \
    && chown -R datapilot:datapilot /app

USER datapilot
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/api/health', timeout=4).read()" || exit 1
# Bind loopback by default unless an authenticated Caddy reverse proxy forwards external traffic
ENV DATAPILOT_HOST=127.0.0.1
CMD ["sh", "-c", "if [ \"${DATAPILOT_REQUIRE_WEB_AUTH:-0}\" = \"1\" ] && { [ -z \"${DATAPILOT_WEB_AUTH_USER:-}\" ] || [ -z \"${DATAPILOT_WEB_AUTH_PASSWORD_HASH:-}\" ]; }; then echo 'DATAPILOT_REQUIRE_WEB_AUTH=1 requires DATAPILOT_WEB_AUTH_USER and DATAPILOT_WEB_AUTH_PASSWORD_HASH.' >&2; exit 1; fi; if [ -n \"${DATAPILOT_WEB_AUTH_PASSWORD_HASH:-}\" ]; then uvicorn agent.api:app --host 127.0.0.1 --port 7861 --workers 1 & exec caddy run --config /app/deploy/render.Caddyfile --adapter caddyfile; fi; exec uvicorn agent.api:app --host ${DATAPILOT_HOST:-127.0.0.1} --port ${PORT:-7860} --workers 1"]
