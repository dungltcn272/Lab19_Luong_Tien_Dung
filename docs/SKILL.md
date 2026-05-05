# Kỹ năng và Tổ chức Code (SKILL.md)

Tài liệu này định nghĩa cấu trúc mã nguồn và các kỹ năng lập trình cần thiết để hoàn thành Lab 19.

## 1. Tổ chức mã nguồn đề xuất
Dự án nên được tổ chức thành các module/file để dễ quản lý hoặc gộp chung trong 1 file Jupyter Notebook (`.ipynb`):

- `data_processing`: Chứa các hàm đọc dữ liệu, làm sạch văn bản (Tech Company Corpus).
- `extraction`: 
  - Tích hợp OpenAI API/LangChain để trích xuất thực thể (Entity) và quan hệ (Relation).
  - Trả về danh sách các bộ ba (Triples).
- `graph_builder`:
  - Khởi tạo và xây dựng đồ thị từ danh sách Triples.
  - Hỗ trợ chọn linh hoạt giữa NetworkX, Neo4j, hoặc NodeRAG.
- `retriever`:
  - Hàm trích xuất thực thể từ câu hỏi.
  - Hàm tìm kiếm và duyệt đồ thị (2-hop traversal).
  - Textualization: Chuyển đổi subgraph thành context text.
- `generator`: Gửi context (từ GraphRAG hoặc Flat RAG) và câu hỏi cho LLM để tạo câu trả lời.
- `evaluation`: Kịch bản đánh giá, chạy benchmark các câu hỏi trên cả Flat RAG và GraphRAG, đo lường thời gian và token usage.

## 2. Các kỹ năng (Skills) cốt lõi cần thực hiện
- **Prompt Engineering**: Thiết kế prompt hiệu quả để LLM trích xuất chính xác cấu trúc (Subject, Predicate, Object) từ văn bản không cấu trúc. Cần biết cách yêu cầu LLM trả về định dạng JSON ổn định.
- **Graph Manipulation (NetworkX / Neo4j)**: 
  - Khởi tạo đồ thị, thêm node, thêm edge.
  - Xử lý vấn đề trùng lặp node (deduplication) để đồ thị không bị phình to bởi các node trùng tên.
  - Viết các câu lệnh Cypher cơ bản (nếu chọn sử dụng Neo4j) để insert và query dữ liệu.
- **Graph Traversal**: Hiểu và triển khai được thuật toán duyệt BFS để lấy các node lân cận của một node đích trong phạm vi 1-hop hoặc 2-hop.
- **Vector Search (ChromaDB/Faiss)**: Cấu hình và thiết lập một pipeline Flat RAG thông thường (chia chunk, tạo embedding, lưu vector db, tìm kiếm độ tương đồng) để làm cơ sở đánh giá chéo.
- **LLM Integration**: Quản lý chuỗi (chains) bằng LangChain (hoặc code thuần) nối luồng thực thi từ lúc nhận câu hỏi đến lúc sinh câu trả lời.
