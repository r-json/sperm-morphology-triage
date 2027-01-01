# Multi-stage single-container image for SpermTriage Enterprise Workbench
# Ready for Hugging Face Spaces (Docker SDK, port 7860) and self-hosted CPU servers.

# --- Stage 1: Build Next.js static workbench ---
FROM node:22-alpine AS web-builder
WORKDIR /web
COPY demo/web/package.json demo/web/package-lock.json* ./
RUN npm ci || npm install
COPY demo/web/ ./
RUN NEXT_EXPORT=true npm run build

# --- Stage 2: CPU Python + FastAPI serving API + built workbench ---
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    SPERMTRIAGE_STATIC_DIR=/app/static

WORKDIR /app

# Install CPU PyTorch wheels first, then spermtriage + FastAPI backend
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY models/ ./models/
COPY design/ ./design/
COPY demo/api/ ./demo/api/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -e ".[demo]"

COPY --from=web-builder /web/out /app/static

# Non-root user for Hugging Face Spaces / enterprise container hardening
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860
CMD ["sh", "-c", "uvicorn demo.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
