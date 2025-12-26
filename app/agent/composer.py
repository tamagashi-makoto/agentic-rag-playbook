"""Composer component for generating structured responses."""

import time
from typing import Any

from app.common.logging_config import get_logger
from app.common.types import AgentPhase, Citation, SearchResult
from app.llm.base import BaseLLM
from app.agent.state import AgentContext
from app.rag.citations import CitationFormatter

logger = get_logger(__name__)

COMPOSER_SYSTEM_PROMPT = """あなたは、検索結果を基に構造化された回答を生成する専門家です。

回答の構成:
1. **要点**: 質問への直接的な回答（2-3文）
2. **詳細**: 関連する詳細情報（箇条書き可）
3. **引用**: 情報の出典を明記
4. **次のアクション**: ユーザーが取るべき推奨アクション

ルール:
- ソース文書にある情報のみを使用する
- 不確かな場合は明示する
- 専門用語には簡単な説明を付ける
"""


class Composer:
    """Composes structured responses from retrieved information."""

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    async def compose(
        self, context: AgentContext, sources: list[SearchResult]
    ) -> tuple[str, list[Citation]]:
        start_time = time.time()
        step = context.add_step(
            phase=AgentPhase.SYNTHESIZE,
            input_data={"query": context.state.original_query, "source_count": len(sources)},
        )
        context_text = self._format_sources(sources)
        prompt = f"""質問: {context.state.original_query}\n\nソース:\n{context_text}\n\n構造化された回答を生成してください。"""

        try:
            response = await self.llm.generate(
                prompt=prompt, system_prompt=COMPOSER_SYSTEM_PROMPT, temperature=0.5
            )
            composed_response = response.content
            citations = CitationFormatter.extract_citations(sources)
            context.set_draft_response(composed_response)
            context.update_step(step.id, {"response_length": len(composed_response)}, (time.time() - start_time) * 1000)
            return composed_response, citations
        except Exception as e:
            logger.error("Composition failed", error=str(e))
            fallback = self._create_fallback_response(context, sources)
            return fallback, CitationFormatter.extract_citations(sources)

    def finalize(self, context: AgentContext, response: str, citations: list[Citation]) -> str:
        step = context.add_step(phase=AgentPhase.FINAL, input_data={"response_length": len(response)})
        final_response = CitationFormatter.format_response_with_citations(response, citations, style="footnote")
        context.set_final_response(final_response, citations)
        context.mark_complete()
        context.update_step(step.id, {"final_response_length": len(final_response)}, 0)
        return final_response

    def _format_sources(self, sources: list[SearchResult]) -> str:
        if not sources:
            return "No sources."
        parts = []
        for i, s in enumerate(sources[:10], 1):
            content = s.chunk.content[:500] + "..." if len(s.chunk.content) > 500 else s.chunk.content
            parts.append(f"[{i}] {s.chunk.source}\n{content}")
        return "\n\n".join(parts)

    def _create_fallback_response(self, context: AgentContext, sources: list[SearchResult]) -> str:
        if not sources:
            return f"「{context.state.original_query}」に関する情報が見つかりませんでした。"
        snippets = [f"- {s.chunk.source}: {s.chunk.content[:100]}..." for s in sources[:3]]
        return f"関連情報:\n" + "\n".join(snippets)
