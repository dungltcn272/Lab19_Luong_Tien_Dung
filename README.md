# 🕸️ Lab 19: Xây dựng hệ thống GraphRAG với Tech Company Corpus

Dự án này là bài Lab 19 tập trung vào việc xây dựng hệ thống **GraphRAG (Graph Retrieval-Augmented Generation)** từ đầu bằng LangChain và NetworkX. Hệ thống giúp so sánh sức mạnh của GraphRAG đối với Flat RAG truyền thống khi giải quyết các câu hỏi yêu cầu tư duy nối chuỗi đa bước (Multi-hop Reasoning).

---

## 🎯 Tóm tắt Logic & Luồng chạy (Pipeline)

Toàn bộ hệ thống chạy qua 3 bước chính:

1. **Indexing (Trích xuất dữ liệu)**:
   - Hệ thống đọc file corpus (`data/tech_company_corpus.txt`), cắt thành các đoạn nhỏ.
   - LLM (`gpt-4o-mini`) kết hợp với `StructuredOutput` của LangChain sẽ đọc từng đoạn và ép kiểu trả về một cấu trúc JSON nghiêm ngặt chứa các bộ ba `(Subject, Predicate, Object)`.
   - Ví dụ: `("OpenAI", "FOUNDED_IN", "2015")`.

2. **Graph Construction (Xây dựng đồ thị)**:
   - Các bộ ba (triples) được đưa vào thư viện **NetworkX** để dựng thành đồ thị có hướng (DiGraph).
   - Đồ thị sẽ tự động xử lý việc khử trùng lặp (deduplication) cho các node/edge có cùng tên và xuất ảnh đồ thị ra file `knowledge_graph.png`.

3. **Querying (Truy vấn và So sánh)**:
   - **Hệ thống Flat RAG**: Đưa câu hỏi vào FAISS VectorDB để tìm ra đoạn văn bản giống nhất (k=1) dựa trên vector ngữ nghĩa (Semantic Search).
   - **Hệ thống GraphRAG**:
     - *Bước 1*: Dùng LLM bóc tách thực thể chính (Keyword) từ câu hỏi (VD: "OpenAI").
     - *Bước 2*: Dùng thuật toán duyệt đồ thị theo chiều rộng (BFS - `nx.ego_graph`) quét bán kính 2-hop xung quanh node "OpenAI".
     - *Bước 3*: Gộp các cạnh tìm được trong subgraph thành đoạn văn bản (Textualization) làm Context và đưa cho LLM sinh đáp án cuối cùng.

---

## 📂 Cấu trúc thư mục

```text
Lab19-LuongTienDung/
│
├── src/                # Module chứa source code lõi
│   ├── data_processing.py # Đọc và xử lý (chunk) văn bản
│   ├── extraction.py      # Trích xuất Triplets bằng LLM
│   ├── graph_builder.py   # Xây dựng và vẽ đồ thị NetworkX
│   ├── retriever.py       # Truy xuất Keyword và duyệt đồ thị BFS (2-hop)
│   └── generator.py       # Gửi thông tin cho LLM sinh đáp án cuối cùng
│
├── docs/               # Chứa các tài liệu Markdown
│   ├── SPEC.md            # Mô tả chi tiết yêu cầu bài Lab
│   ├── SKILL.md           # Kỹ năng và kiến trúc áp dụng
│   ├── BaoCao_Lab19.md    # BÁO CÁO TỔNG KẾT, phân tích kết quả & chi phí
│   └── log.md             # Nhật ký quá trình code
│
├── outputs/            # Nơi lưu các kết quả xuất ra từ hệ thống
│   ├── knowledge_graph.png        # Bức ảnh đồ thị tri thức trực quan
│   └── benchmark_with_metrics.csv # Kết quả chạy test kèm chi phí/thời gian
│
├── data/
│   └── tech_company_corpus.txt    # Bộ dữ liệu đầu vào chứa 26 sự kiện
│
├── main.py             # File chạy luồng sinh đồ thị cơ bản
├── evaluation.py       # Chạy Benchmark 20 câu hỏi và tính toán chi phí (USD)
├── auto_grader.py      # Hệ thống LLM-as-a-judge tự động chấm điểm CSV
├── requirements.txt
├── .env                # Lưu cấu hình (VD: OPENAI_API_KEY)
└── .gitignore
```

---

## 🚀 Hướng dẫn sử dụng

### 1. Cài đặt môi trường
Đảm bảo bạn đã có file `.env` khai báo `OPENAI_API_KEY=sk-...`. Sau đó cài đặt các thư viện:
```bash
pip install -r requirements.txt
```

### 2. Sinh Đồ thị Tri thức (Knowledge Graph)
Lệnh này sẽ chạy Pipeline cơ bản: Đọc dữ liệu -> Trích xuất > Vẽ đồ thị > Thử truy vấn 1 câu mẫu. Ảnh đồ thị sẽ được xuất ra thư mục `outputs/`.
```bash
python main.py
```

### 3. Đánh giá Benchmark và Đo lường
Lệnh này chạy so sánh song song Flat RAG và GraphRAG trên **20 câu hỏi** (cả dễ lẫn khó). Đồng thời, module `get_openai_callback()` sẽ tính toán chính xác số $USD bị trừ và thời gian trễ. Kết quả lưu tại `outputs/benchmark_with_metrics.csv`.
```bash
python evaluation.py
```

### 4. Chấm điểm Tự động
Sử dụng một LLM độc lập để làm "Giám khảo khách quan", tự động đọc file CSV sinh ra ở Bước 3 để cho điểm (0 hoặc 1) và nhận xét lỗi sai của từng hệ thống.
```bash
python auto_grader.py
```

---

## 🏆 Tóm tắt Kết quả

- **Flat RAG**: Đạt **12/20 điểm**. Chạy siêu nhanh và cực rẻ, nhưng gục ngã hoàn toàn trước các câu hỏi đòi hỏi tư duy bắc cầu và dễ bị mắc lỗi "ảo giác" (nhầm tên công ty thành sản phẩm).
- **GraphRAG**: Đạt **19/20 điểm**. Trả lời xuất sắc và logic mọi câu hỏi khó. Không bị ảo giác. Bù lại, hệ thống này tiêu tốn chi phí đắt hơn ~150 lần cho khâu Indexing và thời gian chờ lâu hơn do phải gọi LLM liên tục.

*(Chi tiết về báo cáo điểm số và phân tích chi phí Token, mời xem tại file `docs/BaoCao_Lab19.md`)*
