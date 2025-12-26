"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.common.logging_config import setup_logging
from app.api.routes import router
from app.api.middleware import LoggingMiddleware, TimeoutMiddleware

# Setup logging
setup_logging()

# Create app
app = FastAPI(
    title="Agentic RAG Playbook",
    description="Production-ready Agentic RAG with planning, verification, and structured responses",
    version=__version__,
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(LoggingMiddleware)
app.add_middleware(TimeoutMiddleware, timeout=120)

# Include routes
app.include_router(router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Agentic RAG Playbook",
        "version": __version__,
        "docs": "/docs",
    }


def main():
    """Run the application."""
    import uvicorn
    from app.common.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )


if __name__ == "__main__":
    main()
