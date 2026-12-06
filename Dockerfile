# Base image pinned by version AND content digest: the build cannot drift.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

# The project has ZERO third-party dependencies (see pyproject.toml), so there is
# no `pip install` step, no network access at build time and nothing to resolve.
ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY policy ./policy
COPY data ./data

RUN useradd --create-home auditor && mkdir -p /app/out && chown auditor /app/out
USER auditor

# Default: prove the invariants (test suite), then audit the sample day end-to-end.
CMD ["sh", "-c", "python -m unittest discover -s tests -q && python -m voiceaudit run --data data/sample --out out"]
