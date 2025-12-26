"""Evaluation metrics for RAG and agent performance."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.common.types import EvaluationMetrics
from app.agent.state import AgentContext
from app.eval.faithfulness import FaithfulnessEvaluator
from app.eval.agentic_metrics import AgenticMetricsCalculator

logger = get_logger(__name__)


class EvaluationRunner:
    """Runs evaluation on agent executions."""

    def __init__(self):
        self.faithfulness_evaluator = FaithfulnessEvaluator()
        self.agentic_calculator = AgenticMetricsCalculator()
        settings = get_settings()
        self.runs_path = Path(settings.runs_path)

    def evaluate(self, context: AgentContext) -> EvaluationMetrics:
        """Evaluate an agent run."""
        # Basic metrics
        loop_count = context.loop_count
        clarification_count = len(context.state.clarifying_questions)
        citation_count = len(context.state.citations)

        # Faithfulness
        sources = [r.chunk.content for r in context.get_all_results()[:5]]
        faithfulness = self.faithfulness_evaluator.evaluate(
            context.state.final_response or context.state.draft_response, sources
        )

        # Agentic metrics
        agentic = self.agentic_calculator.calculate(context)

        # Duration
        duration = 0.0
        if context.state.completed_at and context.state.started_at:
            duration = (context.state.completed_at - context.state.started_at).total_seconds() * 1000

        metrics = EvaluationMetrics(
            run_id=context.run_id,
            loop_count=loop_count,
            clarification_count=clarification_count,
            citation_count=citation_count,
            faithfulness_score=faithfulness,
            decomposition_quality=agentic["decomposition_quality"],
            sub_query_count=agentic["sub_query_count"],
            sub_query_redundancy=agentic["redundancy"],
            retrieval_efficiency=agentic["retrieval_efficiency"],
            search_count=context.search_count,
            avg_top_k=agentic["avg_results_per_search"],
            verification_trigger_rate=agentic["verification_trigger_rate"],
            citation_density=agentic["citation_density"],
            total_duration_ms=duration,
        )

        logger.info("Evaluation complete", run_id=context.run_id, faithfulness=faithfulness)
        return metrics

    def save_evaluation(self, metrics: EvaluationMetrics, run_dir: Path | None = None) -> Path:
        """Save evaluation results."""
        if run_dir is None:
            run_dir = self.runs_path / f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save JSON
        json_path = run_dir / "evaluation.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, ensure_ascii=False, indent=2)

        # Save Markdown
        md_path = run_dir / "evaluation.md"
        md_content = self._format_markdown(metrics)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        return run_dir

    def _format_markdown(self, metrics: EvaluationMetrics) -> str:
        return f"""# Evaluation Report

**Run ID**: {metrics.run_id}

## Basic Metrics
| Metric | Value |
|--------|-------|
| Loop Count | {metrics.loop_count} |
| Clarification Count | {metrics.clarification_count} |
| Citation Count | {metrics.citation_count} |
| Faithfulness Score | {metrics.faithfulness_score:.2f} |
| Duration (ms) | {metrics.total_duration_ms:.0f} |

## Agentic Metrics
| Metric | Value |
|--------|-------|
| Decomposition Quality | {metrics.decomposition_quality:.2f} |
| Sub-query Count | {metrics.sub_query_count} |
| Sub-query Redundancy | {metrics.sub_query_redundancy:.2f} |
| Retrieval Efficiency | {metrics.retrieval_efficiency:.2f} |
| Search Count | {metrics.search_count} |
| Avg Top-K | {metrics.avg_top_k:.1f} |
| Verification Trigger Rate | {metrics.verification_trigger_rate:.2f} |
| Citation Density | {metrics.citation_density:.4f} |
"""
