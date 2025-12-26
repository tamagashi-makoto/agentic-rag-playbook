"""Pytest configuration and fixtures."""

import pytest
import asyncio
from pathlib import Path
from typing import Generator

from app.common.config import Settings
from app.agent.state import AgentContext
from app.llm.stub import StubLLM


@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings."""
    return Settings(
        llm_provider="stub",
        vector_db_type="faiss",
        faiss_index_path="./test_data/faiss_index",
        docs_path="./data/sample_docs",
        runs_path="./test_runs",
        agent_max_loops=3,
        log_level="DEBUG",
    )


@pytest.fixture
def stub_llm() -> StubLLM:
    """Create a stub LLM for testing."""
    return StubLLM()


@pytest.fixture
def sample_context() -> AgentContext:
    """Create a sample agent context."""
    return AgentContext.create(
        query="システムのセキュリティを強化する方法は？",
        max_loops=3,
    )


@pytest.fixture
def test_runs_dir(tmp_path: Path) -> Path:
    """Create temporary runs directory."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(exist_ok=True)
    return runs_dir


@pytest.fixture
def sample_chunks():
    """Create sample chunks for testing."""
    from app.common.types import Chunk

    return [
        Chunk.create(
            content="セキュリティ対策として、多要素認証を導入することをお勧めします。",
            document_id="doc1",
            source="security_policy.md",
            chunk_index=0,
            page=1,
        ),
        Chunk.create(
            content="ファイアウォールの設定を確認し、不要なポートを閉じてください。",
            document_id="doc1",
            source="security_policy.md",
            chunk_index=1,
            page=2,
        ),
        Chunk.create(
            content="定期的なパスワード変更とパスワード強度の確保が重要です。",
            document_id="doc2",
            source="troubleshooting.md",
            chunk_index=0,
            page=1,
        ),
    ]
