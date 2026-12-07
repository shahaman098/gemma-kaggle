# syntax=docker/dockerfile:1
FROM python:3.12-slim

LABEL org.opencontainers.image.title="localize" \
      org.opencontainers.image.description="Deterministic, offline code localization for coding agents" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/localize
COPY dist/*.whl /tmp/localize/
RUN pip install --no-cache-dir /tmp/localize/*.whl \
    && rm -rf /tmp/localize \
    && useradd --create-home --uid 10001 localize

USER localize
WORKDIR /workspace

ENTRYPOINT ["localize"]
CMD ["--version"]
