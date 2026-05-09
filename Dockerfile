FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system deps (for some langchain packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Non-root user for security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# FIX: was "main:app" — main.py is the CLI entry point, not a FastAPI app.
#      The FastAPI application lives in server.py.
#      docker-compose.yml already had this correct (it overrides CMD),
#      but bare `docker run` was silently broken.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]