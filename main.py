"""
Orchestration Giai đoạn 3 + 4: chạy benchmark V1 vs V2 bằng Eval Engine thật,
ra quyết định Release Gate đa tiêu chí, ghi reports/, và phân cụm lỗi + sinh
báo cáo 5-Whys.

Chạy: python main.py   (đọc data/golden_set.jsonl)
"""

import asyncio
import json
import os
import time

from agent.main_agent import MainAgent
from engine.evaluator import EvalEngine
from engine.llm_judge import LLMJudge
from engine.runner import BenchmarkRunner
from analysis.cluster_failures import cluster_failures, pick_worst, render_report

DATASET_PATH = "data/golden_set.jsonl"
COST_INCREASE_LIMIT = 1.2  # V2 không được đắt hơn V1 quá 20%


def load_dataset():
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Thiếu {DATASET_PATH}. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


async def run_benchmark(version: str, dataset: list):
    print(f"🚀 Benchmark {version} ({len(dataset)} cases)...")
    top_k = 5 if version == "v2" else 3
    runner = BenchmarkRunner(MainAgent(version), EvalEngine(top_k=top_k), LLMJudge())
    results = await runner.run_all(dataset)
    summary = {
        "metadata": {
            "version": version,
            "total": len(results),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "metrics": BenchmarkRunner.aggregate(results),
    }
    return results, summary


def release_gate(v1: dict, v2: dict) -> dict:
    """Quyết định Release/Block dựa trên Chất lượng + Retrieval + Chi phí."""
    m1, m2 = v1["metrics"], v2["metrics"]
    d_score = round(m2["avg_score"] - m1["avg_score"], 3)
    d_hit = round(m2["hit_rate"] - m1["hit_rate"], 3)
    cost_ok = m1["total_cost"] == 0 or m2["total_cost"] <= m1["total_cost"] * COST_INCREASE_LIMIT

    checks = {
        "quality (Δavg_score > 0)": d_score > 0,
        "retrieval (hit_rate không giảm)": d_hit >= 0,
        f"cost (tăng ≤ {int((COST_INCREASE_LIMIT - 1) * 100)}%)": cost_ok,
    }
    decision = "APPROVE" if all(checks.values()) else "BLOCK"
    reasons = [f"{'✅' if ok else '❌'} {name}" for name, ok in checks.items()]
    return {
        "decision": decision,
        "deltas": {"avg_score": d_score, "hit_rate": d_hit,
                   "cost_v1": m1["total_cost"], "cost_v2": m2["total_cost"]},
        "reasons": reasons,
    }


async def main():
    dataset = load_dataset()
    if not dataset:
        return

    v1_results, v1_summary = await run_benchmark("v1", dataset)
    v2_results, v2_summary = await run_benchmark("v2", dataset)

    gate = release_gate(v1_summary, v2_summary)

    # --- Ghi reports ---
    os.makedirs("reports", exist_ok=True)
    summary_out = {**v2_summary, "regression": gate}
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, ensure_ascii=False, indent=2)
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)
    with open("reports/regression.json", "w", encoding="utf-8") as f:
        json.dump({"v1": v1_summary, "v2": v2_summary, "gate": gate},
                  f, ensure_ascii=False, indent=2)

    # --- Failure Clustering + 5-Whys (báo cáo từ kết quả V2) ---
    clusters = cluster_failures(v2_results, dataset)
    with open("reports/failure_clusters.json", "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=2)
    worst = pick_worst(v2_results, n=3)
    render_report(v2_summary, clusters, worst, dataset,
                  out_path="analysis/failure_analysis.md")

    # --- In kết quả ---
    print("\n📊 --- REGRESSION V1 vs V2 ---")
    print(f"  avg_score : {v1_summary['metrics']['avg_score']:.2f} -> "
          f"{v2_summary['metrics']['avg_score']:.2f}  (Δ {gate['deltas']['avg_score']:+.2f})")
    print(f"  hit_rate  : {v1_summary['metrics']['hit_rate']:.2f} -> "
          f"{v2_summary['metrics']['hit_rate']:.2f}  (Δ {gate['deltas']['hit_rate']:+.2f})")
    print(f"  cost      : {v1_summary['metrics']['total_cost']} -> "
          f"{v2_summary['metrics']['total_cost']}")
    print("\n🚦 RELEASE GATE:")
    for r in gate["reasons"]:
        print(f"  {r}")
    icon = "✅" if gate["decision"] == "APPROVE" else "❌"
    print(f"\n{icon} QUYẾT ĐỊNH: {gate['decision']}")
    print("\n📝 Đã ghi: reports/summary.json, benchmark_results.json, regression.json, "
          "failure_clusters.json + analysis/failure_analysis.md")


if __name__ == "__main__":
    asyncio.run(main())
