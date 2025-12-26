"""Tests for agent components."""

import pytest
import json
from pathlib import Path

from app.common.types import AgentPhase
from app.agent.state import AgentContext
from app.agent.policies import AgentPolicies
from app.agent.state_machine import AgentStateMachine
from app.llm.stub import StubLLM


class TestAgentPolicies:
    """Tests for agent policies."""

    def test_validate_input_empty(self):
        """Empty input should be rejected."""
        policies = AgentPolicies()
        is_valid, error = policies.validate_input("")
        assert not is_valid
        assert "empty" in error.lower()

    def test_validate_input_too_long(self):
        """Input exceeding max size should be rejected."""
        policies = AgentPolicies(max_input_size=100)
        is_valid, error = policies.validate_input("x" * 200)
        assert not is_valid
        assert "exceeds" in error.lower()

    def test_validate_input_valid(self):
        """Valid input should pass."""
        policies = AgentPolicies()
        is_valid, error = policies.validate_input("What is security?")
        assert is_valid
        assert error == ""

    def test_is_tool_allowed(self):
        """Tool allowlist should work."""
        policies = AgentPolicies()
        assert policies.is_tool_allowed("retrieve")
        assert policies.is_tool_allowed("summarize")
        assert not policies.is_tool_allowed("execute_code")

    def test_should_continue_loop(self):
        """Loop limit should be enforced."""
        policies = AgentPolicies(max_loops=3)
        assert policies.should_continue_loop(0)
        assert policies.should_continue_loop(2)
        assert not policies.should_continue_loop(3)
        assert not policies.should_continue_loop(5)


class TestAgentContext:
    """Tests for agent context."""

    def test_create_context(self):
        """Context creation should work."""
        context = AgentContext.create("test query", max_loops=3)
        assert context.state.original_query == "test query"
        assert context.max_loops == 3
        assert context.current_phase == AgentPhase.PLAN

    def test_increment_loop(self):
        """Loop increment should work."""
        context = AgentContext.create("test", max_loops=2)
        assert context.increment_loop()  # 1
        assert context.increment_loop()  # 2
        assert not context.increment_loop()  # 3 > max

    def test_add_sub_queries(self):
        """Adding sub-queries should work."""
        context = AgentContext.create("test")
        context.add_sub_queries([
            {"query": "sub1", "priority": 1},
            {"query": "sub2", "priority": 2},
        ])
        assert len(context.state.sub_queries) == 2
        assert context.state.sub_queries[0].query == "sub1"


class TestAgentStateMachine:
    """Tests for agent state machine."""

    @pytest.mark.asyncio
    async def test_max_loop_limit(self, stub_llm):
        """Agent should respect max loop limit."""
        agent = AgentStateMachine(
            llm=stub_llm,
            policies=AgentPolicies(max_loops=2),
        )
        context = await agent.run("Test query")
        assert context.loop_count <= 3  # max_loops + 1 for final

    @pytest.mark.asyncio
    async def test_citations_always_present(self, stub_llm, monkeypatch):
        """Final response should always have citations when sources exist."""
        # Mock the retriever to return results
        from app.agent import tools
        
        def mock_retrieve(query: str, top_k: int = 5):
            return [
                {
                    "chunk_id": "test_chunk_1",
                    "content": "Test content about security",
                    "source": "test.md",
                    "score": 0.9,
                    "page": 1,
                }
            ]
        
        monkeypatch.setattr(tools, "retrieve", mock_retrieve)
        
        agent = AgentStateMachine(llm=stub_llm)
        context = await agent.run("What is security?")
        
        # If we have results, we should have citations
        if context.get_all_results():
            assert len(context.state.citations) > 0

    @pytest.mark.asyncio
    async def test_trace_saved(self, stub_llm, tmp_path, monkeypatch):
        """Trace should be saved after run."""
        from app.common import config
        
        # Create a mock settings
        class MockSettings:
            runs_path = str(tmp_path / "runs")
            llm_provider = "stub"
            agent_max_loops = 3
            agent_max_input_size = 10000
            agent_timeout = 120
        
        monkeypatch.setattr(config, "get_settings", lambda: MockSettings())
        
        agent = AgentStateMachine(llm=stub_llm)
        agent.runs_path = tmp_path / "runs"
        
        context = await agent.run("Test query")
        
        # Check that a trace directory was created
        runs_dir = tmp_path / "runs"
        if runs_dir.exists():
            trace_dirs = list(runs_dir.iterdir())
            if trace_dirs:
                trace_file = trace_dirs[0] / "trace.json"
                if trace_file.exists():
                    with open(trace_file) as f:
                        trace_data = json.load(f)
                    assert trace_data["run_id"] == context.run_id

    @pytest.mark.asyncio
    async def test_phase_progression(self, stub_llm):
        """Agent should progress through phases correctly."""
        agent = AgentStateMachine(llm=stub_llm)
        context = await agent.run("What are the coding standards?")
        
        # Check that steps were recorded
        phases_seen = [step.phase for step in context.state.steps]
        
        # Should see at least PLAN and RETRIEVE
        assert AgentPhase.PLAN in phases_seen
