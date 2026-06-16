"""
MainAgent: RAG thật trên corpus PDF đã chunk (data/corpus.jsonl).

Hỗ trợ 2 phiên bản để phục vụ Regression Testing (Giai đoạn 3):
  - v1: retrieval keyword-overlap, top_k=3, prompt cơ bản  (yếu hơn)
  - v2: retrieval bằng embedding (cosine) + rerank keyword, top_k=5, prompt
        nhấn mạnh "chỉ trả lời dựa trên context"            (tốt hơn)

Câu trả lời sinh bằng Ollama (ChatOllama). Nếu Ollama không sẵn sàng hoặc lỗi,
agent rơi về fallback (ghép context) để pipeline vẫn chạy được.
"""

import asyncio
import json
import math
import os
import re
from typing import Dict, List

from engine.llm_utils import (
    DEFAULT_LLM_MODEL,
    GOOGLE_LLM_MODEL,
    LLM_PROVIDER,
    estimate_cost,
    estimate_tokens,
    get_chat_llm,
    get_embeddings,
    llm_available,
)

CORPUS_PATH = os.environ.get("CORPUS_PATH", "data/corpus.jsonl")


def _tokenize(text: str) -> set:
    return set(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class MainAgent:
    def __init__(self, version: str = "v1", corpus_path: str = CORPUS_PATH):
        self.version = version
        self.name = f"SupportAgent-{version}"
        self.top_k = 5 if version == "v2" else 3
        self.use_embeddings = version == "v2"
        self.model = GOOGLE_LLM_MODEL if LLM_PROVIDER == "google" else DEFAULT_LLM_MODEL

        self.corpus: List[Dict] = self._load_corpus(corpus_path)
        self._doc_embeddings = None  # lazy, chỉ cho v2

    @staticmethod
    def _load_corpus(path: str) -> List[Dict]:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    # ----------------------------- Retrieval ----------------------------- #
    def _retrieve_keyword(self, question: str) -> List[Dict]:
        q_tokens = _tokenize(question)
        scored = []
        for doc in self.corpus:
            d_tokens = _tokenize(doc["text"])
            if not d_tokens:
                continue
            overlap = len(q_tokens & d_tokens) / len(q_tokens | d_tokens)
            scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[: self.top_k]]

    def _ensure_doc_embeddings(self):
        if self._doc_embeddings is not None:
            return
        emb = get_embeddings()
        texts = [d["text"] for d in self.corpus]
        self._doc_embeddings = emb.embed_documents(texts)

    def _retrieve_embedding(self, question: str) -> List[Dict]:
        self._ensure_doc_embeddings()
        q_emb = get_embeddings().embed_query(question)
        sims = [(_cosine(q_emb, d_emb), doc)
                for d_emb, doc in zip(self._doc_embeddings, self.corpus)]
        # rerank: cộng thêm điểm keyword-overlap để tinh chỉnh thứ hạng
        q_tokens = _tokenize(question)
        reranked = []
        for sim, doc in sims:
            kw = len(q_tokens & _tokenize(doc["text"])) / (len(q_tokens) or 1)
            reranked.append((sim + 0.2 * kw, doc))
        reranked.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in reranked[: self.top_k]]

    def _retrieve(self, question: str) -> List[Dict]:
        if self.use_embeddings and self.corpus and llm_available():
            try:
                return self._retrieve_embedding(question)
            except Exception:
                pass  # fallback keyword
        return self._retrieve_keyword(question)

    # ----------------------------- Generation ---------------------------- #
    def _build_prompt(self, question: str, contexts: List[str]) -> str:
        ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        if self.version == "v2":
            instruction = (
                "Bạn là trợ lý hỗ trợ. CHỈ trả lời dựa trên Context dưới đây. "
                "Nếu Context không chứa thông tin, hãy nói rõ 'Tôi không có thông tin này "
                "trong tài liệu'. Không bịa đặt."
            )
        else:
            instruction = "Bạn là trợ lý hỗ trợ. Trả lời câu hỏi của người dùng."
        return f"{instruction}\n\nContext:\n{ctx}\n\nCâu hỏi: {question}\nTrả lời:"

    async def _generate(self, question: str, contexts: List[str]) -> str:
        if not llm_available():
            return self._fallback_answer(question, contexts)
        try:
            llm = get_chat_llm(self.model)
            resp = await llm.ainvoke(self._build_prompt(question, contexts))
            return getattr(resp, "content", str(resp)).strip()
        except Exception:
            return self._fallback_answer(question, contexts)

    @staticmethod
    def _fallback_answer(question: str, contexts: List[str]) -> str:
        if not contexts:
            return "Tôi không có thông tin này trong tài liệu."
        return "Dựa trên tài liệu: " + " ".join(contexts)[:500]

    # ------------------------------- Query -------------------------------- #
    async def query(self, question: str) -> Dict:
        retrieved = self._retrieve(question)
        retrieved_ids = [d["id"] for d in retrieved]
        contexts = [d["text"] for d in retrieved]

        answer = await self._generate(question, contexts)

        tokens = estimate_tokens(question, *contexts, answer)
        return {
            "answer": answer,
            "contexts": contexts,
            "retrieved_ids": retrieved_ids,
            "metadata": {
                "model": self.model,
                "version": self.version,
                "tokens_used": tokens,
                "cost": estimate_cost(tokens),
                "sources": sorted({d.get("source", "") for d in retrieved}),
            },
        }


if __name__ == "__main__":
    async def _test():
        agent = MainAgent(version="v2")
        resp = await agent.query("Làm thế nào để đổi mật khẩu?")
        print(json.dumps(resp, ensure_ascii=False, indent=2))

    asyncio.run(_test())
