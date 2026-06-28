# Agent Auditor — API + dashboard container.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    AUDITOR_DB=/data/agent_auditor.db

WORKDIR /app

# Install the package with the API extra.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Persist the SQLite database on a volume.
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 8000

# Bind to 0.0.0.0 inside the container.
CMD ["uvicorn", "agent_auditor.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
