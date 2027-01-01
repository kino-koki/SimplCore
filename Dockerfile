# 生产镜像跑的是**安装产物**（wheel），不是源码树复制。
FROM python:3.12-slim AS base
LABEL org.opencontainers.image.title="SimplCore serving" \
      org.opencontainers.image.description="Attention-free O(1)-state numpy serving" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN python -m pip install --no-cache-dir setuptools wheel "numpy>=2" pyyaml

COPY --chown=65532:65532 pyproject.toml setup.py README.md LICENSE ./
COPY --chown=65532:65532 simplcore/ ./simplcore/
COPY --chown=65532:65532 scripts/ ./scripts/
COPY --chown=65532:65532 configs/ ./configs/
RUN python -m pip install --no-cache-dir --no-build-isolation --no-deps . \
    && rm -rf /app/simplcore /app/scripts /app/configs /app/build /app/*.egg-info

USER 65532:65532
# 权重必须由卷挂载提供；缺权重时服务直接拒绝启动（不跑随机权重）。
ENV SIMPLCORE_CKPT=/tmp/simplcore/final.npz \
    SIMPLCORE_HOST=0.0.0.0 \
    SIMPLCORE_PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/healthz',timeout=2).read()" || exit 1
CMD ["simplcore-serve"]
