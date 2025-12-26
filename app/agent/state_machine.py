"""State machine for agent execution."""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.common.types import AgentPhase
from app.llm.base import BaseLLM
from app.llm.factory import get_llm
from app.agent.state import AgentContext
from app.agent.policies import AgentPolicies
from app.agent.planner import Planner
from app.agent.retriever_agent import RetrieverAgent
from app.agent.verifier import Verifier
from app.agent.composer import Composer

logger = get_logger(__name__)


class AgentStateMachine:
    """State machine for agentic RAG execution."""

    def __init__(self, llm: BaseLLM | None = None, policies: AgentPolicies | None = None):
        self.llm = llm or get_llm()
        self.policies = policies or AgentPolicies.from_settings()
        self.planner = Planner(self.llm, self.policies)
        self.retriever = RetrieverAgent()
        self.verifier = Verifier(self.llm)
        self.composer = Composer(self.llm)
        settings = get_settings()
        self.runs_path = Path(settings.runs_path)

    async def run(self, query: str) -> AgentContext:
        """Run the agent on a query."""
        is_valid, error = self.policies.validate_input(query)
        if not is_valid:
            ctx = AgentContext.create(query, max_loops=self.policies.max_loops)
            ctx.mark_complete(error=error)
            return ctx

        context = AgentContext.create(query, max_loops=self.policies.max_loops)
        logger.info("Starting agent run", run_id=context.run_id, query=query[:100])

        try:
            while self.policies.should_continue_loop(context.loop_count):
                context.increment_loop()
                phase = context.current_phase

                if phase == AgentPhase.PLAN:
                    await self._handle_plan(context)
                elif phase == AgentPhase.RETRIEVE:
                    await self._handle_retrieve(context)
                elif phase == AgentPhase.SYNTHESIZE:
                    await self._handle_synthesize(context)
                elif phase == AgentPhase.VERIFY:
                    await self._handle_verify(context)
                elif phase == AgentPhase.FINAL:
                    break
                elif phase == AgentPhase.CLARIFY:
                    break

            if context.current_phase != AgentPhase.FINAL:
                context.current_phase = AgentPhase.FINAL
                sources = context.get_all_results()
                if sources and not context.state.final_response:
                    response, citations = await self.composer.compose(context, sources)
                    self.composer.finalize(context, response, citations)
                context.mark_complete()

        except Exception as e:
            logger.error("Agent run failed", error=str(e))
            context.mark_complete(error=str(e))

        self._save_trace(context)
        return context

    async def _handle_plan(self, context: AgentContext) -> None:
        result = await self.planner.plan(context)
        if result.get("needs_clarification"):
            context.current_phase = AgentPhase.CLARIFY
        else:
            context.current_phase = AgentPhase.RETRIEVE

    async def _handle_retrieve(self, context: AgentContext) -> None:
        await self.retriever.retrieve(context)
        context.current_phase = AgentPhase.SYNTHESIZE

    async def _handle_synthesize(self, context: AgentContext) -> None:
        sources = context.get_all_results()
        response, citations = await self.composer.compose(context, sources)
        context.current_phase = AgentPhase.VERIFY

    async def _handle_verify(self, context: AgentContext) -> None:
        sources = context.get_all_results()
        result = await self.verifier.verify(context, context.state.draft_response, sources)
        if result.is_valid:
            citations = [r.citation for r in sources]
            self.composer.finalize(context, context.state.draft_response, citations)
            context.current_phase = AgentPhase.FINAL
        elif result.suggested_queries and context.loop_count < self.policies.max_loops:
            context.add_sub_queries([{"query": q, "priority": 1} for q in result.suggested_queries[:2]])
            context.current_phase = AgentPhase.RETRIEVE
        else:
            citations = [r.citation for r in sources]
            self.composer.finalize(context, context.state.draft_response, citations)
            context.current_phase = AgentPhase.FINAL

    def _save_trace(self, context: AgentContext) -> None:
        try:
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            run_dir = self.runs_path / f"{timestamp}_{context.run_id[:8]}"
            run_dir.mkdir(parents=True, exist_ok=True)
            trace_file = run_dir / "trace.json"
            with open(trace_file, "w", encoding="utf-8") as f:
                json.dump(context.to_dict(), f, ensure_ascii=False, indent=2, default=str)
            logger.info("Trace saved", path=str(trace_file))
        except Exception as e:
            logger.error("Failed to save trace", error=str(e))
