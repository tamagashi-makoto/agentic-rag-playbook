"""Planner component for query decomposition and clarification."""

import json
from typing import Any

from app.common.logging_config import get_logger
from app.common.types import AgentPhase
from app.llm.base import BaseLLM
from app.agent.state import AgentContext
from app.agent.policies import AgentPolicies

logger = get_logger(__name__)

PLANNER_SYSTEM_PROMPT = """あなたは、ユーザーの質問を分析し、効果的な検索戦略を立てるプランナーです。

あなたの役割:
1. ユーザーの質問が曖昧または不完全な場合、追加の明確化質問を生成する
2. 複雑な質問を、検索可能なサブクエリに分解する
3. 各サブクエリに優先度を付ける（1が最高）

以下のJSON形式で回答してください:
{
    "needs_clarification": true/false,
    "clarifying_questions": ["質問1", "質問2", ...],
    "sub_queries": [
        {"query": "サブクエリ1", "priority": 1},
        {"query": "サブクエリ2", "priority": 2}
    ]
}

注意:
- needs_clarificationがtrueの場合、clarifying_questionsに質問を入れ、sub_queriesは空にする
- 質問が明確な場合、needs_clarificationはfalseにし、sub_queriesを生成する
- サブクエリは具体的で検索しやすい形式にする
"""


class Planner:
    """Plans the query decomposition and clarification strategy."""

    def __init__(self, llm: BaseLLM, policies: AgentPolicies | None = None):
        """Initialize the planner.

        Args:
            llm: LLM instance for planning.
            policies: Agent policies.
        """
        self.llm = llm
        self.policies = policies or AgentPolicies.from_settings()

    async def plan(self, context: AgentContext) -> dict[str, Any]:
        """Create a plan for handling the user's query.

        Args:
            context: Agent context with the query.

        Returns:
            Planning result dictionary.
        """
        import time

        start_time = time.time()

        # Create step
        step = context.add_step(
            phase=AgentPhase.PLAN,
            input_data={"query": context.state.original_query},
        )

        # Build prompt
        prompt = f"""ユーザーの質問を分析してください:

質問: {context.state.original_query}

この質問について:
1. 追加の明確化が必要かどうか判断してください
2. 必要であれば明確化のための質問を生成してください
3. 検索可能なサブクエリに分解してください
"""

        try:
            response = await self.llm.generate(
                prompt=prompt,
                system_prompt=PLANNER_SYSTEM_PROMPT,
                temperature=0.3,
            )

            # Parse the response
            result = self._parse_response(response.content)

            # Apply policies
            if result.get("sub_queries"):
                result["sub_queries"] = self.policies.limit_sub_queries(
                    result["sub_queries"]
                )

            if result.get("clarifying_questions"):
                result["clarifying_questions"] = self.policies.limit_clarifying_questions(
                    result["clarifying_questions"]
                )

            # Update context
            if result.get("needs_clarification") and result.get("clarifying_questions"):
                context.add_clarifying_questions(result["clarifying_questions"])
            elif result.get("sub_queries"):
                context.add_sub_queries(result["sub_queries"])

            # Update step
            duration_ms = (time.time() - start_time) * 1000
            context.update_step(step.id, result, duration_ms)

            logger.info(
                "Planning complete",
                needs_clarification=result.get("needs_clarification", False),
                sub_query_count=len(result.get("sub_queries", [])),
                clarifying_count=len(result.get("clarifying_questions", [])),
            )

            return result

        except Exception as e:
            logger.error("Planning failed", error=str(e))
            # Return a default plan with the original query
            default_result = {
                "needs_clarification": False,
                "clarifying_questions": [],
                "sub_queries": [
                    {"query": context.state.original_query, "priority": 1}
                ],
            }
            context.add_sub_queries(default_result["sub_queries"])
            return default_result

    def _parse_response(self, content: str) -> dict[str, Any]:
        """Parse the LLM response into a structured plan.

        Args:
            content: LLM response content.

        Returns:
            Parsed plan dictionary.
        """
        # Try to extract JSON from the response
        try:
            # Look for JSON in the response
            import re

            json_match = re.search(r"\{[\s\S]*\}", content)
            if json_match:
                parsed = json.loads(json_match.group())
                return {
                    "needs_clarification": parsed.get("needs_clarification", False),
                    "clarifying_questions": parsed.get("clarifying_questions", []),
                    "sub_queries": parsed.get("sub_queries", []),
                }
        except json.JSONDecodeError:
            pass

        # If JSON parsing fails, create a simple plan
        logger.warning("Failed to parse planner response, using default")
        return {
            "needs_clarification": False,
            "clarifying_questions": [],
            "sub_queries": [],
        }
