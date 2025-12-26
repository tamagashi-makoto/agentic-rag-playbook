.PHONY: help install install-dev install-all ingest run run-stub run-api run-ui test test-cov lint format clean docker-build docker-run

# Default target
help:
	@echo "Agentic RAG Playbook - Available Commands"
	@echo "=========================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install       Install base dependencies"
	@echo "  make install-dev   Install with dev dependencies"
	@echo "  make install-all   Install with all LLM providers"
	@echo ""
	@echo "Data:"
	@echo "  make ingest        Ingest sample documents into vector DB"
	@echo ""
	@echo "Run:"
	@echo "  make run           Run both API and UI (stub LLM)"
	@echo "  make run-stub      Run with stub LLM (default)"
	@echo "  make run-api       Run FastAPI server only"
	@echo "  make run-ui        Run Streamlit UI only"
	@echo ""
	@echo "Development:"
	@echo "  make test          Run tests"
	@echo "  make test-cov      Run tests with coverage"
	@echo "  make lint          Run linter"
	@echo "  make format        Format code"
	@echo "  make clean         Clean generated files"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build  Build Docker image"
	@echo "  make docker-run    Run with Docker Compose"

# Installation
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

install-all:
	pip install -e ".[all-llms,dev]"

# Data ingestion
ingest:
	python -m app.rag.ingest

# Run commands
run: run-stub

run-stub:
	@echo "Starting Agentic RAG with Stub LLM..."
	@export LLM_PROVIDER=stub && \
	(trap 'kill 0' SIGINT; \
	python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload & \
	sleep 2 && \
	python -m streamlit run app/ui/streamlit_app.py --server.port 8501)

run-api:
	python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	python -m streamlit run app/ui/streamlit_app.py --server.port 8501

# Development
test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=app --cov-report=html --cov-report=term-missing

lint:
	ruff check app/ tests/
	mypy app/

format:
	ruff format app/ tests/
	ruff check --fix app/ tests/

clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov .mypy_cache .ruff_cache
	rm -rf build dist *.egg-info
	rm -rf data/faiss_index data/chroma_db
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Docker
docker-build:
	docker build -t agentic-rag-playbook .

docker-run:
	docker-compose up --build
