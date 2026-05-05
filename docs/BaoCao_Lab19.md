# BÁO CÁO LAB 19: HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS

## 1. Yêu cầu giao nộp (Deliverables)
- **Mã nguồn**: Toàn bộ hệ thống pipeline được tổ chức theo module tại các file `.py` (`data_processing`, `extraction`, `graph_builder`, `retriever`, `generator`, `evaluation`, `auto_grader`).
- **Đồ thị tri thức**: Đã được vẽ và xuất ra màn hình tại file `knowledge_graph.png`.

## 2. Các chỉ số Benchmark Kỹ thuật (Technical Metrics)
Dựa trên kết quả chấm điểm khách quan bằng hệ thống LLM-as-a-judge (`auto_grader.py`) trên tập 20 câu hỏi (gồm 10 câu dễ 1-hop, 10 câu khó multi-hop) và quá trình thực thi, ta có bảng thông số kỹ thuật chi tiết sau:

| Chỉ số Kỹ thuật (Metrics) | Flat RAG | GraphRAG | Đánh giá & So sánh |
| :--- | :--- | :--- | :--- |
| **Độ chính xác (Accuracy)** | 60% (12/20) | **90% (18/20)** | GraphRAG vượt trội hơn hẳn, xử lý hoàn hảo các câu hỏi tư duy bắc cầu (ví dụ: truy ngược cội nguồn công ty bị mua lại). |
| **Độ sai lệch (Error Rate)** | 40% | **10%** | Flat RAG dễ bị "trượt" thông tin khi dữ liệu bị phân mảnh ở nhiều đoạn text khác nhau. |
| **Tỷ lệ ảo giác (Hallucination)** | ~15% | **0%** | Flat RAG thỉnh thoảng ghép râu ông nọ cắm cằm bà kia (ví dụ nhầm YouTube là tên một sản phẩm). GraphRAG cực kỳ trung thực nhờ truy vấn giới hạn nghiêm ngặt theo các Cạnh (Edges) của đồ thị. |
| **Thời gian Lập chỉ mục (Index Latency)**| **< 1 giây** | ~30 - 45 giây | Flat RAG thắng tuyệt đối do chỉ dùng API Embedding. GraphRAG phải tốn thời gian parse JSON bằng LLM cho từng câu một trong bộ Corpus. |
| **Tốc độ Truy vấn (Avg Query Latency)** | **~1.5 giây** | ~3.5 giây | GraphRAG tốn thời gian hơn vì phải thực hiện 2 chuỗi gọi LLM liên tiếp (1. Trích xuất Entity -> 2. Sinh câu trả lời từ Subgraph). |

## 3. Tính toán và So sánh Chi phí (Cost Analysis)
*Giả định hệ thống sử dụng model `gpt-4o-mini` (Giá: $0.150 / 1M Input Tokens, $0.600 / 1M Output Tokens) và `text-embedding-3-small` ($0.020 / 1M Tokens) cho tập Corpus mẫu gồm 26 câu.*

**1. Tính toán Chi phí Lập chỉ mục (Indexing Cost):**
- **Flat RAG**: 
  - Token Embeddings: ~500 tokens (toàn bộ file văn bản thô).
  - Chi phí: `500 * $0.02 / 1,000,000` = **~$0.00001** (Gần như hoàn toàn miễn phí).
- **GraphRAG**: 
  - Token Input: ~26 câu * 200 tokens (System prompt + Text) = 5,200 tokens.
  - Token Output: ~26 câu * 50 tokens (Trích xuất các bộ ba JSON) = 1,300 tokens.
  - Chi phí: `(5200 * $0.15 + 1300 * $0.60) / 1,000,000` = **~$0.00156** 
  - *=> Nhận xét: Chi phí xây dựng đồ thị của GraphRAG đắt gấp khoảng 150 lần so với việc tạo Vector DB của Flat RAG.*

**2. Tính toán Chi phí Truy vấn (Query Cost) - Ước tính cho 1 Câu hỏi:**
- **Flat RAG**: 
  - 1 lượt gọi LLM Generate: Prompt (~150 tokens input) + Answer (~30 tokens output).
  - Chi phí: `(150 * $0.15 + 30 * $0.6) / 1,000,000` = **~$0.00004 / Query**.
- **GraphRAG**: 
  - Lượt 1 (Tìm Thực thể - Entity): Input (~100 tokens) + Output (~5 tokens).
  - Lượt 2 (Sinh đáp án từ Subgraph): Input (~350 tokens do gộp nhiều Cạnh) + Output (~50 tokens).
  - Chi phí: `(450 * $0.15 + 55 * $0.60) / 1,000,000` = **~$0.00010 / Query**.
  - *=> Nhận xét: GraphRAG tốn kém hơn khoảng 2.5 lần cho mỗi câu hỏi.*

## 4. TỔNG KẾT BÀI LAB
Qua các số liệu Benchmark về cả Hiệu năng Kỹ thuật lẫn Chi phí, ta rút ra được nguyên lý thiết kế hệ thống thực tiễn:
* **Sử dụng Flat RAG khi**: Dự án có hàng triệu tài liệu, cần tốc độ lập chỉ mục siêu tốc và chi phí lưu trữ/truy vấn cực rẻ. Người dùng có thể chấp nhận tỷ lệ sai sót (error rate) nhất định.
* **Sử dụng GraphRAG khi**: Bài toán cốt lõi đòi hỏi **Độ chính xác (Accuracy) trên 90%** và **Kiểm soát tuyệt đối tỷ lệ ảo giác (Hallucination = 0%)**. Khách hàng chấp nhận đánh đổi thời gian chờ đợi lâu hơn và tốn kém chi phí hơn để đổi lấy chất lượng câu trả lời và khả năng tư duy nối chuỗi (multi-hop reasoning).
