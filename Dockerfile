FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN python -m pip install --no-cache-dir numpy==2.* pyyaml

FROM base AS runtime
COPY --chown=65532:65532 simplcore/ ./simplcore/
COPY --chown=65532:65532 scripts/ ./scripts/
COPY --chown=65532:65532 configs/ ./configs/
COPY --chown=65532:65532 corpus.txt vocab.json pyproject.toml ./
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/healthz',timeout=2).read()" || exit 1
CMD ["python", "scripts/serve.py", "--config", "simplcore/production/defaults.json"]
