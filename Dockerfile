# syntax=docker/dockerfile:1
FROM rust:1.92-slim-bookworm AS rust-build
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/build && /opt/build/bin/pip install --no-cache-dir maturin==1.17.3
ENV PYO3_PYTHON=/opt/build/bin/python
WORKDIR /src
COPY Cargo.toml Cargo.lock pyproject.toml ./
COPY src ./src
RUN cargo test --release --locked
RUN /opt/build/bin/maturin build --release --locked --interpreter /opt/build/bin/python --out /wheels

FROM python:3.11-slim-bookworm AS model-download
COPY scripts/download_model.py /download_model.py
RUN python /download_model.py /models

FROM python:3.11-slim-bookworm AS runtime
ARG SOURCE_REVISION=unknown
LABEL org.opencontainers.image.title="HyperDou-Net CPU" \
      org.opencontainers.image.source="https://github.com/hdppppppp/HyperDou" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision=$SOURCE_REVISION
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    RAYON_NUM_THREADS=1 AI_THREADS=1 AI_DECISION_TIMEOUT_MS=5000 \
    MODEL_PATH=/opt/models/hyperdou_net_v1.0_bf16.pt SOURCE_REVISION=$SOURCE_REVISION \
    CUDA_VISIBLE_DEVICES=""
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/hyperdou
COPY deploy/requirements.txt ./deploy/requirements.txt
COPY --from=rust-build /wheels /tmp/wheels
RUN pip install --no-cache-dir 'torch==2.16.0+cpu' --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r deploy/requirements.txt /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels
COPY --from=model-download /models /opt/models
COPY hyperdou ./hyperdou
COPY service ./service
COPY scripts ./scripts
COPY tests ./tests
COPY LICENSE ./LICENSE
RUN useradd --system --uid 10001 --no-create-home app
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).read()"
CMD ["python", "-m", "uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "16", "--timeout-keep-alive", "5", "--no-access-log"]
