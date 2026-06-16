"""
EvalEngine: đối tượng `evaluator` truyền cho BenchmarkRunner.

Gộp 2 nhóm metric:
  - Retrieval (Hit Rate / MRR) qua RetrievalEvaluator.
  - RAGAS: faithfulness + answer relevancy qua Ollama (single-turn scoring),
    có fallback heuristic lexical khi Ollama/RAGAS lỗi.
"""

import re
from typing import Dict, List

from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_utils import llm_available


def _tokens(text: str) -> set:
    return set(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def _overlap(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class EvalEngine:
    def __init__(self, top_k: int = 3, use_ragas: bool = True):
        self.retrieval = RetrievalEvaluator(top_k=top_k)
        self.use_ragas = use_ragas
        self._faith = None
        self._rel = None

    def _ensure_ragas(self):
        """Khởi tạo lười các metric RAGAS (chỉ khi Ollama sẵn sàng)."""
        if self._faith is not None:
            return
        from engine.llm_utils import (
            get_ragas_embeddings,
            get_ragas_llm,
            patch_ragas_compat,
        )

        patch_ragas_compat()
        from ragas.metrics import Faithfulness, ResponseRelevancy

        llm = get_ragas_llm()
        emb = get_ragas_embeddings()
        self._faith = Faithfulness(llm=llm)
        self._rel = ResponseRelevancy(llm=llm, embeddings=emb)

    async def _ragas_scores(self, question: str, answer: str,
                            contexts: List[str], gt: str) -> Dict:
        self._ensure_ragas()
        from ragas.dataset_schema import SingleTurnSample

        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts or [""],
            reference=gt,
        )
        faith = await self._faith.single_turn_ascore(sample)
        rel = await self._rel.single_turn_ascore(sample)
        return {"faithfulness": float(faith), "relevancy": float(rel)}

    def _fallback_scores(self, question: str, answer: str,
                         contexts: List[str]) -> Dict:
        ctx = " ".join(contexts or [])
        return {
            "faithfulness": round(_overlap(answer, ctx), 3),
            "relevancy": round(_overlap(answer, question), 3),
        }

    async def score(self, case: Dict, response: Dict) -> Dict:
        retrieval = self.retrieval.score(case, response)
        answer = response.get("answer", "")
        contexts = response.get("contexts", [])
        question = case.get("question", "")
        gt = case.get("expected_answer", "")

        if self.use_ragas and llm_available():
            try:
                ragas = await self._ragas_scores(question, answer, contexts, gt)
            except Exception:
                ragas = self._fallback_scores(question, answer, contexts)
        else:
            ragas = self._fallback_scores(question, answer, contexts)

        return {"retrieval": retrieval, **ragas}
