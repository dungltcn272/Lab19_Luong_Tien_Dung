import os
from dotenv import load_dotenv

from src.data_processing import load_corpus, chunk_text
from src.extraction import extract_triples
from src.graph_builder import GraphBuilder
from src.retriever import extract_main_entity, traverse_graph, textualize_subgraph
from src.generator import generate_answer

# Tải các biến môi trường
load_dotenv()

def main():
    print("=== PIPELINE GRAPHRAG ===")
    
    file_path = "data/tech_company_corpus.txt"
    if not os.path.exists(file_path):
        print(f"Không tìm thấy file {file_path}.")
        return
        
    # ==========================================
    # BƯỚC 1: INDEXING (Trích xuất)
    # ==========================================
    print("\n[BƯỚC 1] Đang đọc và trích xuất dữ liệu...")
    text = load_corpus(file_path)
    chunks = chunk_text(text)
    
    all_triples = []
    for chunk in chunks:
        triples = extract_triples(chunk)
        all_triples.extend(triples)
        
    print(f"-> Trích xuất hoàn tất {len(all_triples)} bộ ba (triples).")

    # ==========================================
    # BƯỚC 2: CONSTRUCTION (Xây dựng đồ thị)
    # ==========================================
    print("\n[BƯỚC 2] Đang xây dựng đồ thị tri thức (Knowledge Graph)...")
    builder = GraphBuilder()
    builder.add_triples(all_triples)
    graph = builder.get_graph()
    builder.visualize("outputs/knowledge_graph.png")

    # ==========================================
    # BƯỚC 3: QUERYING (Thực thi truy vấn)
    # ==========================================
    print("\n[BƯỚC 3] Thực thi truy vấn với GraphRAG...")
    question = "OpenAI được thành lập vào năm nào và bởi những ai?"
    print(f"Câu hỏi: {question}")
    
    # 3.1. Trích xuất thực thể chính từ câu hỏi
    entity = extract_main_entity(question)
    print(f"-> Thực thể chính: '{entity}'")
    
    # 3.2. Tìm node tương ứng và duyệt các node lân cận (2-hop)
    subgraph = traverse_graph(graph, entity, hop=2)
    print(f"-> Đã trích xuất Subgraph gồm {subgraph.number_of_nodes()} nodes và {subgraph.number_of_edges()} edges xung quanh '{entity}'.")
    
    # 3.3. Textualization (Chuyển đổi đồ thị thành văn bản)
    context = textualize_subgraph(subgraph)
    print(f"-> Context thu được từ Graph:\n   {context}")
    
    # 3.4. Generator (Sinh câu trả lời)
    print("\nĐang sinh câu trả lời...")
    answer = generate_answer(question, context)
    print(f"\n=> TRẢ LỜI: {answer}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("LỖI: Chưa cấu hình OPENAI_API_KEY trong file .env")
    else:
        main()
