"""Tests for evaluation components."""

import pytest

from app.common.types import AgentPhase
from app.agent.state import AgentContext
from app.eval.faithfulness import FaithfulnessEvaluator
from app.eval.agentic_metrics import AgenticMetricsCalculator


class TestFaithfulnessEvaluator:
    """Tests for faithfulness evaluator."""

    def test_high_faithfulness(self):
        """Response closely matching sources should have high score."""
        evaluator = FaithfulnessEvaluator()
        
        response = "The system uses microservices architecture with PostgreSQL database."
        sources = [
            "Our system is built on microservices architecture.",
            "We use PostgreSQL as the primary database.",
        ]
        
        score = evaluator.evaluate(response, sources)
        assert score >= 0.7

    def test_low_faithfulness(self):
        """Response not matching sources should have low score."""
        evaluator = FaithfulnessEvaluator()
        
        response = "The company was founded in 2020 and has 500 employees."
        sources = [
            "The system uses microservices architecture.",
            "Authentication is handled via JWT tokens.",
        ]
        
        score = evaluator.evaluate(response, sources)
        assert score < 0.5

    def test_empty_response(self):
        """Empty response should have zero score."""
        evaluator = FaithfulnessEvaluator()
        
        score = evaluator.evaluate("", ["Some source"])
        assert score == 0.0

    def test_empty_sources(self):
        """Empty sources should have zero score."""
        evaluator = FaithfulnessEvaluator()
        
        score = evaluator.evaluate("Some response", [])
        assert score == 0.0

    def test_identify_unsupported_claims(self):
        """Should identify claims not in sources."""
        evaluator = FaithfulnessEvaluator()
        
        response = "The API uses REST. The company has 1000 employees. Security is important."
        sources = ["Our API follows REST principles. Security is a top priority."]
        
        unsupported = evaluator.identify_unsupported_claims(response, sources)
        
        # "The company has 1000 employees" should be unsupported
        assert any("employees" in claim.lower() for claim in unsupported)


class TestAgenticMetricsCalculator:
    """Tests for agentic metrics calculator."""

    def test_basic_metrics(self):
        """Basic metrics calculation should work."""
        calculator = AgenticMetricsCalculator()
        context = AgentContext.create("Test query")
        
        # Add some sub-queries
        context.add_sub_queries([
            {"query": "sub1", "priority": 1},
            {"query": "sub2", "priority": 2},
        ])
        context.search_count = 2
        context.total_results_fetched = 10
        
        metrics = calculator.calculate(context)
        
        assert metrics["sub_query_count"] == 2
        assert metrics["avg_results_per_search"] == 5.0

    def test_decomposition_quality(self):
        """Decomposition quality should be calculated."""
        calculator = AgenticMetricsCalculator()
        context = AgentContext.create("Test query")
        
        # Add diverse sub-queries
        context.add_sub_queries([
            {"query": "security policy", "priority": 1},
            {"query": "performance tuning", "priority": 2},
            {"query": "api guidelines", "priority": 3},
        ])
        
        # Mark as answered
        for sq in context.state.sub_queries:
            sq.answered = True
        
        metrics = calculator.calculate(context)
        quality = metrics["decomposition_quality"]
        
        assert 0 <= quality <= 1

    def test_redundancy_detection(self):
        """Should detect redundant sub-queries."""
        calculator = AgenticMetricsCalculator()
        context = AgentContext.create("Test query")
        
        # Add redundant sub-queries
        context.add_sub_queries([
            {"query": "security policy guidelines", "priority": 1},
            {"query": "security policy rules", "priority": 2},  # Similar
        ])
        
        metrics = calculator.calculate(context)
        redundancy = metrics["redundancy"]
        
        # Should detect some redundancy
        assert redundancy > 0

    def test_citation_density(self):
        """Citation density should be calculated."""
        calculator = AgenticMetricsCalculator()
        context = AgentContext.create("Test query")
        
        from app.common.types import Citation
        
        context.state.final_response = "This is a test response with 50 characters approximately."
        context.state.citations = [
            Citation(chunk_id="c1", source="doc1.md"),
            Citation(chunk_id="c2", source="doc2.md"),
        ]
        
        metrics = calculator.calculate(context)
        density = metrics["citation_density"]
        
        # 2 citations / ~50 chars ≈ 0.04
        assert density > 0

    def test_verification_trigger_rate(self):
        """Verification trigger rate should be calculated."""
        calculator = AgenticMetricsCalculator()
        context = AgentContext.create("Test query")
        
        # Add steps simulating verification followed by re-retrieval
        from app.common.types import AgentStep
        
        context.state.steps = [
            AgentStep.create(AgentPhase.PLAN, {"query": "test"}),
            AgentStep.create(AgentPhase.RETRIEVE, {}),
            AgentStep.create(AgentPhase.VERIFY, {}),
            AgentStep.create(AgentPhase.RETRIEVE, {}),  # Re-retrieval after verify
            AgentStep.create(AgentPhase.VERIFY, {}),
            AgentStep.create(AgentPhase.FINAL, {}),
        ]
        
        metrics = calculator.calculate(context)
        rate = metrics["verification_trigger_rate"]
        
        # 1 out of 2 verifications triggered re-retrieval
        assert rate == 0.5
