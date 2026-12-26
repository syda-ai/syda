FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install system dependencies (libpq for PostgreSQL; pango + a font for WeasyPrint PDFs; libmagic for syda.templates)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    libpq-dev \
    libpango-1.0-0 \
    libpangoft2-1.0-0 \
    libharfbuzz-subset0 \
    fonts-dejavu-core \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv from Astral official image
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /bin/

# Copy syda core library (for editable source dependency)
COPY syda /app/syda
COPY pyproject.toml /app/pyproject.toml

# Copy platform backend source and configuration
COPY platform/backend /app/platform/backend

WORKDIR /app/platform/backend

# Install backend + syda core exactly as pinned in uv.lock
RUN uv sync --locked --no-cache

# Extensions (scripts/install-extension.sh) may list extra packages they need.
RUN for f in extensions/*/requirements.txt; do [ ! -f "$f" ] || uv pip install --no-cache --python .venv/bin/python -r "$f"; done

# Run as an unprivileged user with fixed IDs (10001:10001) so shared volumes
# can rely on them. The data and code-gen socket directories are pre-created so
# named volumes mounted there inherit this ownership on first use.
RUN groupadd --system --gid 10001 syda \
    && useradd --system --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin syda \
    && mkdir -p data/jobs data/settings /run/syda-codegen \
    && chown -R syda:syda data /run/syda-codegen
USER syda

# The syda user can't write to /app; give fontconfig (WeasyPrint PDFs) a writable cache.
ENV PATH="/app/platform/backend/.venv/bin:$PATH" \
    XDG_CACHE_HOME=/tmp/.cache

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
