from typing import List, Dict


class RetrievalEvaluator:
    """Đánh giá chất lượng tầng Retrieval bằng Hit Rate và MRR.

    Phải chứng minh Retrieval tốt trước khi đánh giá Generation: nếu retriever
    lấy sai context thì điểm Faithfulness/Answer thấp là do Retrieval chứ không
    phải do LLM sinh.
    """

    def __init__(self, top_k: int = 3):
        self.top_k = top_k

    def calculate_hit_rate(self, expected_ids: List[str], retrieved_ids: List[str],
                           top_k: int = 3) -> float:
        """1.0 nếu có ít nhất 1 expected_id nằm trong top_k của retrieved_ids."""
        top_retrieved = retrieved_ids[:top_k]
        hit = any(doc_id in top_retrieved for doc_id in expected_ids)
        return 1.0 if hit else 0.0

    def calculate_mrr(self, expected_ids: List[str], retrieved_ids: List[str]) -> float:
        """Mean Reciprocal Rank: 1/vị trí (1-indexed) của expected_id đầu tiên."""
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in expected_ids:
                return 1.0 / (i + 1)
        return 0.0

    def score(self, case: Dict, response: Dict) -> Dict:
        """Tính Hit Rate & MRR cho 1 case.

        Case 'out-of-context' (expected rỗng) thì retrieval không áp dụng -> None.
        """
        expected = case.get("expected_retrieval_ids", []) or []
        retrieved = response.get("retrieved_ids", []) or []
        if not expected:
            return {"hit_rate": None, "mrr": None}
        return {
            "hit_rate": self.calculate_hit_rate(expected, retrieved, self.top_k),
            "mrr": self.calculate_mrr(expected, retrieved),
        }

    async def evaluate_batch(self, dataset: List[Dict], agent) -> Dict:
        """Chạy retrieval độc lập cho cả bộ dữ liệu (đánh giá Retrieval stage).

        Bỏ qua các case không có ground-truth (vd out-of-context).
        """
        per_case = []
        hits, mrrs = [], []
        for case in dataset:
            expected = case.get("expected_retrieval_ids", []) or []
            if not expected:
                continue
            resp = await agent.query(case["question"])
            s = self.score(case, resp)
            per_case.append({"id": case.get("id"), **s})
            hits.append(s["hit_rate"])
            mrrs.append(s["mrr"])
        n = len(hits) or 1
        return {
            "avg_hit_rate": sum(hits) / n,
            "avg_mrr": sum(mrrs) / n,
            "evaluated": len(hits),
            "per_case": per_case,
        }
