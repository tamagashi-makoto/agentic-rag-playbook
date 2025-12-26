# =============================================================================
# Agentic RAG Playbook - Dockerfile
# =============================================================================
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml README.md ./
COPY app/ ./app/
COPY data/ ./data/

# Install Python dependencies
RUN pip install -e ".[all-llms]"

# Create runs directory
RUN mkdir -p runs

# Expose ports
EXPOSE 8000 8501

# Default command (can be overridden)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8000 & streamlit run app/ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
