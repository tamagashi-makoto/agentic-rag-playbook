"""Stub LLM for local testing without external API calls."""

import json
import re
from typing import Any

from app.common.logging_config import get_logger
from app.llm.base import BaseLLM, LLMResponse, ToolDefinition

logger = get_logger(__name__)


class StubLLM(BaseLLM):
    """Stub LLM that provides deterministic responses for testing.

    This LLM simulates the PLAN → RETRIEVE → VERIFY → FINAL flow
    by returning scenario-appropriate responses.
    """

    def __init__(self, model: str = "stub-llm", **kwargs: Any):
        """Initialize the stub LLM."""
        super().__init__(model=model, **kwargs)
        self._call_count = 0
        self._phase = "plan"

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a stub response based on prompt content."""
        self._call_count += 1

        # Detect phase from prompt content
        prompt_lower = prompt.lower()

        # Planning phase detection
        if "plan" in prompt_lower or "decompose" in prompt_lower or "sub-quer" in prompt_lower:
            content = self._generate_plan_response(prompt)
        # Verification phase detection
        elif "verify" in prompt_lower or "check" in prompt_lower or "evidence" in prompt_lower:
            content = self._generate_verify_response(prompt)
        # Synthesis/composition phase detection
        elif "synthesize" in prompt_lower or "compose" in prompt_lower or "answer" in prompt_lower:
            content = self._generate_compose_response(prompt)
        # Summarization
        elif "summarize" in prompt_lower or "summary" in prompt_lower:
            content = self._generate_summary_response(prompt)
        else:
            content = self._generate_default_response(prompt)

        logger.debug(
            "Stub LLM generated response",
            call_count=self._call_count,
            prompt_length=len(prompt),
            response_length=len(content),
        )

        return LLMResponse(
            content=content,
            model=self.model,
            finish_reason="stop",
            usage={"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4},
        )

    async def generate_with_tools(
        self,
        prompt: str,
        tools: list[ToolDefinition],
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a stub response with simulated tool calls."""
        self._call_count += 1

        prompt_lower = prompt.lower()
        tool_calls = []

        # Check if we should call retrieve tool
        if any(t.name == "retrieve" for t in tools):
            if "search" in prompt_lower or "find" in prompt_lower or "retrieve" in prompt_lower:
                # Extract a query from the prompt
                query = self._extract_query(prompt)
                tool_calls.append({
                    "id": f"call_{self._call_count}",
                    "name": "retrieve",
                    "arguments": {"query": query, "top_k": 5},
                })

        # Check if we should call summarize tool
        if any(t.name == "summarize" for t in tools):
            if "summarize" in prompt_lower:
                tool_calls.append({
                    "id": f"call_{self._call_count}_sum",
                    "name": "summarize",
                    "arguments": {"text": "Sample text to summarize", "max_length": 200},
                })

        # Check if we should call judge_faithfulness tool
        if any(t.name == "judge_faithfulness" for t in tools):
            if "verify" in prompt_lower or "check" in prompt_lower:
                tool_calls.append({
                    "id": f"call_{self._call_count}_judge",
                    "name": "judge_faithfulness",
                    "arguments": {
                        "answer": "The draft answer to verify",
                        "sources": ["Source 1 content", "Source 2 content"],
                    },
                })

        if tool_calls:
            content = ""
            finish_reason = "tool_calls"
        else:
            content = await self._generate_content_response(prompt, tools)
            finish_reason = "stop"

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=self.model,
            finish_reason=finish_reason,
            usage={"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4},
        )

    def _generate_plan_response(self, prompt: str) -> str:
        """Generate a planning phase response."""
        # Check if it's an ambiguous query
        if "improve" in prompt.lower() or "better" in prompt.lower():
            return json.dumps({
                "needs_clarification": True,
                "clarifying_questions": [
                    "具体的にどの側面を改善したいですか？（パフォーマンス、セキュリティ、可読性など）",
                    "現在直面している具体的な問題はありますか？",
                    "改善の優先度が高い機能は何ですか？",
                ],
                "sub_queries": [],
            })

        # Default: decompose into sub-queries
        return json.dumps({
            "needs_clarification": False,
            "clarifying_questions": [],
            "sub_queries": [
                {"query": "システムアーキテクチャの概要", "priority": 1},
                {"query": "セキュリティポリシーと設計", "priority": 2},
                {"query": "パフォーマンス最適化の手法", "priority": 3},
            ],
        })

    def _generate_verify_response(self, prompt: str) -> str:
        """Generate a verification phase response."""
        # Simulate verification result
        return json.dumps({
            "is_valid": True,
            "has_evidence_gaps": False,
            "has_contradictions": False,
            "has_hallucination_risk": False,
            "issues": [],
            "suggested_queries": [],
            "confidence": 0.85,
        })

    def _generate_compose_response(self, prompt: str) -> str:
        """Generate a composition/synthesis phase response."""
        return """## 回答

### 要点
システムの改善には、以下の3つの主要な領域に焦点を当てることが推奨されます：

1. **アーキテクチャの最適化**: マイクロサービスパターンの採用
2. **セキュリティの強化**: 多層防御戦略の実装
3. **パフォーマンスの向上**: キャッシュ戦略とデータベース最適化

### 詳細

#### アーキテクチャ
現在のモノリシック構造から、ドメイン駆動設計に基づいたマイクロサービスへの移行を検討してください。

#### セキュリティ
- 入力バリデーションの強化
- 認証・認可の見直し
- 監査ログの実装

#### パフォーマンス
- Redis等のキャッシュレイヤーの導入
- SQLクエリの最適化
- 非同期処理の活用

### 次のアクション
1. 現状のボトルネック分析を実施
2. セキュリティ監査を依頼
3. 段階的な移行計画を策定

"""

    def _generate_summary_response(self, prompt: str) -> str:
        """Generate a summary response."""
        return "このドキュメントは、システム設計のベストプラクティスと実装ガイドラインについて説明しています。主要なトピックには、アーキテクチャパターン、セキュリティ考慮事項、およびパフォーマンス最適化が含まれます。"

    def _generate_default_response(self, prompt: str) -> str:
        """Generate a default response."""
        return "ご質問ありがとうございます。ドキュメントを分析した結果、以下の情報が関連していると考えられます。詳細については、引用された資料をご参照ください。"

    async def _generate_content_response(
        self, prompt: str, tools: list[ToolDefinition]
    ) -> str:
        """Generate content when not calling tools."""
        return self._generate_compose_response(prompt)

    def _extract_query(self, prompt: str) -> str:
        """Extract a search query from the prompt."""
        # Try to find quoted text
        quoted = re.findall(r'"([^"]+)"', prompt)
        if quoted:
            return quoted[0]

        # Try to find text after common keywords
        patterns = [
            r"search for:?\s*(.+?)(?:\n|$)",
            r"find:?\s*(.+?)(?:\n|$)",
            r"query:?\s*(.+?)(?:\n|$)",
        ]
        for pattern in patterns:
            match = re.search(pattern, prompt, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        # Default query
        return "システム設計とアーキテクチャ"

    def reset(self) -> None:
        """Reset the stub state."""
        self._call_count = 0
        self._phase = "plan"
