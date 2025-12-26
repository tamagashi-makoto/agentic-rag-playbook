"""Verifier component for checking response faithfulness."""

import json
import time
from typing import Any

from app.common.logging_config import get_logger
from app.common.types import AgentPhase, SearchResult, VerificationResult
from app.llm.base import BaseLLM
from app.agent.state import AgentContext
from app.agent.tools import judge_faithfulness

logger = get_logger(__name__)

VERIFIER_SYSTEM_PROMPT = """あなたは、生成された回答の品質を検証する検証者です。

あなたの役割:
1. 回答がソース文書に基づいているか（根拠があるか）を確認する
2. 矛盾している情報がないかを確認する
3. 幻覚（ソースにない情報の捏造）のリスクを評価する
4. 追加の検索が必要かどうかを判断する

以下のJSON形式で回答してください:
{
    "is_valid": true/false,
    "has_evidence_gaps": true/false,
    "has_contradictions": true/false,
    "has_hallucination_risk": true/false,
    "issues": ["問題点1", "問題点2", ...],
    "suggested_queries": ["追加検索クエリ1", ...],
    "confidence": 0.0-1.0
}
"""


class Verifier:
    """Verifies response quality and faithfulness."""

    def __init__(self, llm: BaseLLM, min_confidence: float = 0.7):
        """Initialize the verifier.

        Args:
            llm: LLM instance for verification.
            min_confidence: Minimum confidence for passing verification.
        """
        self.llm = llm
        self.min_confidence = min_confidence

    async def verify(
        self,
        context: AgentContext,
        draft_response: str,
        sources: list[SearchResult],
    ) -> VerificationResult:
        """Verify a draft response against sources.

        Args:
            context: Agent context.
            draft_response: The draft response to verify.
            sources: Source documents used.

        Returns:
            VerificationResult.
        """
        start_time = time.time()

        # Create step
        step = context.add_step(
            phase=AgentPhase.VERIFY,
            input_data={
                "draft_response_length": len(draft_response),
                "source_count": len(sources),
            },
        )

        context.verification_count += 1

        # First, use the tool-based approach
        source_texts = [s.chunk.content for s in sources[:5]]  # Limit sources
        tool_result = judge_faithfulness(draft_response, source_texts)

        # Then, use LLM for more nuanced verification
        try:
            llm_result = await self._llm_verify(draft_response, sources)
            result = self._combine_results(tool_result, llm_result)
        except Exception as e:
            logger.warning("LLM verification failed, using tool result only", error=str(e))
            result = VerificationResult(
                is_valid=tool_result["is_faithful"],
                has_evidence_gaps=tool_result["coverage"] < 0.5,
                has_contradictions=False,
                has_hallucination_risk=tool_result["coverage"] < 0.3,
                issues=tool_result.get("issues", []),
                suggested_queries=[],
            )

        # Update step
        duration_ms = (time.time() - start_time) * 1000
        context.update_step(
            step.id,
            {
                "is_valid": result.is_valid,
                "has_evidence_gaps": result.has_evidence_gaps,
                "has_contradictions": result.has_contradictions,
                "has_hallucination_risk": result.has_hallucination_risk,
                "issues": result.issues,
            },
            duration_ms,
        )

        logger.info(
            "Verification complete",
            is_valid=result.is_valid,
            issues_count=len(result.issues),
        )

        return result

    async def _llm_verify(
        self, draft_response: str, sources: list[SearchResult]
    ) -> dict[str, Any]:
        """Use LLM for verification.

        Args:
            draft_response: The response to verify.
            sources: Source documents.

        Returns:
            Verification result dictionary.
        """
        # Format sources
        source_text = "\n\n".join(
            f"[Source {i+1}: {s.chunk.source}]\n{s.chunk.content[:500]}"
            for i, s in enumerate(sources[:5])
        )

        prompt = f"""以下の回答を検証してください。

回答:
{draft_response}

ソース文書:
{source_text}

この回答について:
1. ソース文書に基づいているか確認してください
2. 矛盾がないか確認してください
3. 幻覚（捏造）のリスクを評価してください
"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            temperature=0.1,
        )

        return self._parse_response(response.content)

    def _parse_response(self, content: str) -> dict[str, Any]:
        """Parse LLM verification response.

        Args:
            content: LLM response content.

        Returns:
            Parsed verification dictionary.
        """
        try:
            import re

            json_match = re.search(r"\{[\s\S]*\}", content)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

        # Default to valid if parsing fails
        return {
            "is_valid": True,
            "has_evidence_gaps": False,
            "has_contradictions": False,
            "has_hallucination_risk": False,
            "issues": [],
            "suggested_queries": [],
            "confidence": 0.8,
        }

    def _combine_results(
        self, tool_result: dict[str, Any], llm_result: dict[str, Any]
    ) -> VerificationResult:
        """Combine tool and LLM verification results.

        Args:
            tool_result: Result from judge_faithfulness tool.
            llm_result: Result from LLM verification.

        Returns:
            Combined VerificationResult.
        """
        # Combine issues
        all_issues = list(set(
            tool_result.get("issues", []) + llm_result.get("issues", [])
        ))

        # Determine overall validity
        tool_valid = tool_result.get("is_faithful", True)
        llm_valid = llm_result.get("is_valid", True)
        confidence = llm_result.get("confidence", tool_result.get("confidence", 0.8))

        is_valid = (tool_valid and llm_valid) or confidence >= self.min_confidence

        return VerificationResult(
            is_valid=is_valid,
            has_evidence_gaps=llm_result.get("has_evidence_gaps", False),
            has_contradictions=llm_result.get("has_contradictions", False),
            has_hallucination_risk=llm_result.get("has_hallucination_risk", False)
                or tool_result.get("coverage", 1.0) < 0.3,
            issues=all_issues,
            suggested_queries=llm_result.get("suggested_queries", []),
        )
