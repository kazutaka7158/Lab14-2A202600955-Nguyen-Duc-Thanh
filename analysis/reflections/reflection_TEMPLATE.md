# Reflection cá nhân — [Tên Sinh Viên] ([MSSV])

> Sao chép file này thành `reflection_[Tên_SV].md` cho mỗi thành viên và điền đầy đủ.
> Chấm theo rubric cá nhân (40đ): Engineering Contribution (15), Technical Depth (15), Problem Solving (10).

## 1. Đóng góp kỹ thuật (Engineering Contribution — 15đ)
- Module/phần tôi phụ trách: [vd: Multi-Judge consensus, Async Runner, Retrieval Eval, SDG...]
- Đóng góp cụ thể (kèm commit/PR): [liệt kê]
- Vì sao phần này phức tạp / khó: [giải trình]

## 2. Chiều sâu kỹ thuật (Technical Depth — 15đ)
Giải thích bằng hiểu biết của bạn (không copy):
- **MRR (Mean Reciprocal Rank):** [định nghĩa + vì sao đo retrieval bằng MRR thay vì chỉ accuracy]
- **Cohen's Kappa:** [đo cái gì giữa 2 judge, khác gì với agreement rate thô]
- **Position Bias:** [là gì, vì sao phải đổi chỗ A/B khi dùng LLM làm judge]
- **Trade-off Chi phí ↔ Chất lượng:** [vd: chọn provider/model nào, vì sao; ý tưởng giảm 30% chi phí eval]

## 3. Giải quyết vấn đề (Problem Solving — 10đ)
- Vấn đề khó gặp khi xây hệ thống: [vd: RAGAS + langchain xung đột phiên bản, Ollama OOM trên CPU, rate-limit free tier...]
- Cách tôi chẩn đoán và xử lý: [mô tả]
- Bài học rút ra: [ngắn gọn]

## 4. Liên hệ kết quả benchmark
- Nhìn vào `reports/summary.json` và `analysis/failure_analysis.md`, tôi rút ra: [nhận xét về hit_rate/agreement/cluster lỗi lớn nhất và hướng cải tiến]
