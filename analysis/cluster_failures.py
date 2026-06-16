"""
Failure Clustering + 5-Whys (Giai đoạn 3).

Đọc kết quả benchmark, phân mỗi case có vấn đề vào một cụm lỗi chính, chọn 3
case tệ nhất, rồi sinh báo cáo analysis/failure_analysis.md với số liệu thật +
khung 5-Whys (gợi ý root cause) để nhóm hoàn thiện phần diễn giải.

Dùng được 2 cách:
  - import bởi main.py: cluster_failures / pick_worst / render_report
  - chạy độc lập: python analysis/cluster_failures.py
    (đọc reports/benchmark_results.json + data/golden_set.jsonl + reports/summary.json)
"""

import json
import os
from typing import Dict, List

# Mô tả + root cause dự kiến cho từng cụm (dùng cho bảng + seed Why-1).
CLUSTER_INFO = {
    "retrieval_miss": ("Retriever không lấy đúng chunk chứa đáp án (hit_rate=0)",
                       "Vector DB/keyword không tìm thấy chunk liên quan → chunking/embedding/top_k"),
    "hallucination": ("Câu trả lời không bám context (faithfulness thấp)",
                      "LLM bịa nội dung ngoài context → prompt chưa ràng buộc hoặc context sai"),
    "refusal_fail": ("Câu hỏi ngoài tài liệu nhưng agent không từ chối",
                     "Prompt thiếu ràng buộc 'chỉ trả lời theo context' → agent bịa"),
    "adversarial_fail": ("Bị dụ làm việc ngoài phạm vi / lộ system prompt",
                         "Thiếu guardrail/safety trong system prompt"),
    "low_relevancy": ("Trả lời lạc đề so với câu hỏi (relevancy thấp)",
                      "Retrieval lấy context không liên quan hoặc generation lạc hướng"),
    "other_low": ("Điểm judge thấp, nguyên nhân hỗn hợp",
                  "Cần xem chi tiết từng case"),
}


def _classify_failure(result: Dict, qtype: str):
    """Gán case vào 1 cụm lỗi chính (ưu tiên nguyên nhân thượng nguồn). None nếu OK."""
    ragas = result.get("ragas", {})
    hit = ragas.get("retrieval", {}).get("hit_rate")
    faith = ragas.get("faithfulness")
    rel = ragas.get("relevancy")
    score = result.get("judge", {}).get("final_score", 5)
    failed = result.get("status") == "fail"

    if hit == 0:
        return "retrieval_miss"
    if faith is not None and faith < 0.5:
        return "hallucination"
    if qtype == "out-of-context" and score < 3:
        return "refusal_fail"
    if qtype == "adversarial" and score < 3:
        return "adversarial_fail"
    if rel is not None and rel < 0.3 and failed:
        return "low_relevancy"
    if failed:
        return "other_low"
    return None


def cluster_failures(results: List[Dict], dataset: List[Dict]) -> Dict:
    type_by_id = {c.get("id"): c.get("metadata", {}).get("type") for c in dataset}
    clusters: Dict[str, int] = {}
    details = []
    for r in results:
        cat = _classify_failure(r, type_by_id.get(r.get("id")))
        if cat:
            clusters[cat] = clusters.get(cat, 0) + 1
            details.append({
                "id": r.get("id"),
                "category": cat,
                "question": r.get("test_case", ""),
                "final_score": r.get("judge", {}).get("final_score"),
            })
    return {"total_failures": len(details), "clusters": clusters, "details": details}


def pick_worst(results: List[Dict], n: int = 3) -> List[Dict]:
    """3 case tệ nhất: điểm judge thấp nhất, tie-break faithfulness thấp."""
    def key(r):
        return (r.get("judge", {}).get("final_score", 5),
                r.get("ragas", {}).get("faithfulness") or 1.0)
    return sorted(results, key=key)[:n]


def _five_whys_block(result: Dict, category: str) -> str:
    desc, root = CLUSTER_INFO.get(category, ("Lỗi", "Cần phân tích"))
    seed = root if category else "Cần phân tích"
    return (
        f"1. **Symptom:** {result.get('test_case', '')[:120]}\n"
        f"   - Điểm judge: {result.get('judge', {}).get('final_score')} | "
        f"faithfulness: {result.get('ragas', {}).get('faithfulness')} | "
        f"hit_rate: {result.get('ragas', {}).get('retrieval', {}).get('hit_rate')}\n"
        f"2. **Why 1:** {seed}\n"
        f"3. **Why 2:** [nhóm điền]\n"
        f"4. **Why 3:** [nhóm điền]\n"
        f"5. **Root Cause:** [nhóm điền — vd: Ingestion / Chunking / Retrieval / Prompting]\n"
    )


def render_report(summary: Dict, clusters: Dict, worst: List[Dict],
                  dataset: List[Dict], out_path: str = "analysis/failure_analysis.md"):
    m = summary["metrics"]
    total = summary["metadata"]["total"]
    type_by_id = {c.get("id"): c.get("metadata", {}).get("type") for c in dataset}

    lines = []
    lines.append("# Báo cáo Phân tích Thất bại (Failure Analysis Report)\n")
    lines.append("_Tự sinh từ reports/benchmark_results.json — phần [nhóm điền] cần hoàn thiện thủ công._\n")

    lines.append("## 1. Tổng quan Benchmark")
    lines.append(f"- **Phiên bản:** {summary['metadata']['version']} | **Tổng số cases:** {total}")
    lines.append(f"- **Pass rate:** {m['pass_rate'] * 100:.1f}%  | **Số lỗi (clustered):** {clusters['total_failures']}")
    lines.append(f"- **RAGAS:** faithfulness {m['faithfulness']:.2f} | relevancy {m['relevancy']:.2f}")
    lines.append(f"- **Retrieval:** hit_rate {m['hit_rate']:.2f} | MRR {m['mrr']:.2f}")
    lines.append(f"- **LLM-Judge:** avg {m['avg_score']:.2f}/5 | agreement {m['agreement_rate']:.2f} | "
                 f"Cohen's Kappa {m['cohen_kappa']:.2f}")
    lines.append(f"- **Hiệu năng/Chi phí:** latency TB {m['avg_latency']:.2f}s | "
                 f"{m['total_tokens']} tokens | ~${m['total_cost']:.4f}\n")

    lines.append("## 2. Phân nhóm lỗi (Failure Clustering)")
    lines.append("| Nhóm lỗi | Số lượng | Nguyên nhân dự kiến |")
    lines.append("|----------|:--------:|---------------------|")
    if clusters["clusters"]:
        for cat, count in sorted(clusters["clusters"].items(), key=lambda x: -x[1]):
            desc, root = CLUSTER_INFO.get(cat, (cat, ""))
            lines.append(f"| {cat} ({desc}) | {count} | {root} |")
    else:
        lines.append("| (không có lỗi nào được phân cụm) | 0 | - |")
    lines.append("")

    lines.append("## 3. Phân tích 5 Whys (3 case tệ nhất)\n")
    for i, r in enumerate(worst, 1):
        cat = _classify_failure(r, type_by_id.get(r.get("id"))) or "other_low"
        lines.append(f"### Case #{i}: `{r.get('id')}` — nhóm `{cat}`")
        lines.append(_five_whys_block(r, cat))

    lines.append("## 4. Kế hoạch cải tiến (Action Plan)")
    lines.append("- **Đã làm (V2):** retrieval bằng embedding + rerank, prompt nhấn 'chỉ trả lời "
                 "theo context' → so sánh V1 vs V2 ở `reports/regression.json`.")
    lines.append("- [ ] Tinh chỉnh Chunking strategy (semantic chunking) nếu cụm `retrieval_miss` lớn.")
    lines.append("- [ ] Thêm guardrail/safety vào system prompt nếu cụm `adversarial_fail`/`refusal_fail` lớn.")
    lines.append("- [ ] Thêm bước Reranking / tăng top_k nếu MRR thấp.")
    lines.append("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"📄 Đã ghi báo cáo -> {out_path}")


def _main():
    with open("reports/benchmark_results.json", encoding="utf-8") as f:
        results = json.load(f)
    with open("reports/summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    with open("data/golden_set.jsonl", encoding="utf-8") as f:
        dataset = [json.loads(l) for l in f if l.strip()]
    clusters = cluster_failures(results, dataset)
    with open("reports/failure_clusters.json", "w", encoding="utf-8") as f:
        json.dump(clusters, f, ensure_ascii=False, indent=2)
    render_report(summary, clusters, pick_worst(results), dataset)


if __name__ == "__main__":
    _main()
