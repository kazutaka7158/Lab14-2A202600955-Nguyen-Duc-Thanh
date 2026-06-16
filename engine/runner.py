import asyncio
import time
from typing import Dict, List

from engine.llm_judge import LLMJudge


class BenchmarkRunner:
    """Chạy benchmark async cho toàn bộ dataset.

    evaluator: đối tượng có async score(case, response) -> {retrieval, faithfulness, relevancy}
    judge:     đối tượng có async evaluate_multi_judge(q, a, gt) -> {...}
    """

    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge

    async def run_single_test(self, test_case: Dict) -> Dict:
        start_time = time.perf_counter()

        # 1. Gọi Agent (RAG)
        response = await self.agent.query(test_case["question"])
        latency = time.perf_counter() - start_time

        # 2. RAGAS + Retrieval metrics
        eval_scores = await self.evaluator.score(test_case, response)

        # 3. Multi-Judge consensus
        judge_result = await self.judge.evaluate_multi_judge(
            test_case["question"],
            response["answer"],
            test_case.get("expected_answer", ""),
        )

        meta = response.get("metadata", {})
        return {
            "id": test_case.get("id"),
            "test_case": test_case["question"],
            "agent_response": response["answer"],
            "retrieved_ids": response.get("retrieved_ids", []),
            "latency": round(latency, 3),
            "tokens": meta.get("tokens_used", 0),
            "cost": meta.get("cost", 0.0),
            "ragas": eval_scores,
            "judge": judge_result,
            "status": "fail" if judge_result["final_score"] < 3 else "pass",
        }

    async def run_all(self, dataset: List[Dict], batch_size: int = 5) -> List[Dict]:
        """Chạy song song theo batch_size để tránh quá tải LLM/Ollama."""
        results = []
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]
            tasks = [self.run_single_test(case) for case in batch]
            results.extend(await asyncio.gather(*tasks))
        return results

    @staticmethod
    def aggregate(results: List[Dict]) -> Dict:
        """Tổng hợp metrics toàn cục từ kết quả per-case."""
        n = len(results) or 1

        def _avg(vals):
            vals = [v for v in vals if v is not None]
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        # Cohen's Kappa giữa 2 judge đầu tiên (nếu có individual_scores)
        models = list(results[0]["judge"]["individual_scores"].keys()) if results else []
        kappa = 0.0
        if len(models) >= 2:
            la = [round(r["judge"]["individual_scores"][models[0]]) for r in results]
            lb = [round(r["judge"]["individual_scores"][models[1]]) for r in results]
            kappa = LLMJudge.cohen_kappa(la, lb)

        return {
            "avg_score": _avg([r["judge"]["final_score"] for r in results]),
            "pass_rate": round(sum(1 for r in results if r["status"] == "pass") / n, 4),
            "hit_rate": _avg([r["ragas"]["retrieval"]["hit_rate"] for r in results]),
            "mrr": _avg([r["ragas"]["retrieval"]["mrr"] for r in results]),
            "faithfulness": _avg([r["ragas"].get("faithfulness") for r in results]),
            "relevancy": _avg([r["ragas"].get("relevancy") for r in results]),
            "agreement_rate": _avg([r["judge"]["agreement_rate"] for r in results]),
            "cohen_kappa": kappa,
            "avg_latency": _avg([r["latency"] for r in results]),
            "total_tokens": sum(r["tokens"] for r in results),
            "total_cost": round(sum(r["cost"] for r in results), 6),
        }


if __name__ == "__main__":
    # Demo nhỏ: chạy engine trên vài case của golden_set (fallback nếu thiếu Ollama).
    import json
    import os
    from agent.main_agent import MainAgent
    from engine.evaluator import EvalEngine

    async def _demo():
        path = "data/golden_set.jsonl"
        if not os.path.exists(path):
            print("⚠️ Chưa có data/golden_set.jsonl. Chạy data/synthetic_gen.py trước.")
            return
        with open(path, encoding="utf-8") as f:
            dataset = [json.loads(l) for l in f if l.strip()][:5]
        runner = BenchmarkRunner(MainAgent("v2"), EvalEngine(top_k=5), LLMJudge())
        results = await runner.run_all(dataset)
        print(json.dumps(BenchmarkRunner.aggregate(results), ensure_ascii=False, indent=2))

    asyncio.run(_demo())
