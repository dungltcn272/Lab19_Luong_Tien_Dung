import os
import time
import pandas as pd
from dotenv import load_dotenv

from src.data_processing import load_corpus, chunk_text
from src.extraction import extract_triples
from src.graph_builder import GraphBuilder
from src.retriever import extract_main_entity, traverse_graph, textualize_subgraph
from src.generator import generate_answer

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.callbacks.manager import get_openai_callback

load_dotenv()

def setup_flat_rag(chunks):
    print("-> Khởi tạo Vector Database cho Flat RAG...")
    start_time = time.time()
    with get_openai_callback() as cb:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        docs = [Document(page_content=c) for c in chunks]
        vector_store = FAISS.from_documents(docs, embeddings)
    latency = time.time() - start_time
    return vector_store, latency, cb.total_cost

def query_flat_rag(vector_store, question, k=1):
    start_time = time.time()
    with get_openai_callback() as cb:
        docs = vector_store.similarity_search(question, k=k)
        context = " ".join([d.page_content for d in docs])
        ans = generate_answer(question, context)
    latency = time.time() - start_time
    return ans, latency, cb.total_cost

def setup_graph_rag(chunks):
    print("-> Khởi tạo Knowledge Graph cho GraphRAG (Sẽ tốn chút thời gian)...")
    start_time = time.time()
    all_triples = []
    with get_openai_callback() as cb:
        for chunk in chunks:
            all_triples.extend(extract_triples(chunk))
    
    builder = GraphBuilder()
    builder.add_triples(all_triples)
    graph = builder.get_graph()
    latency = time.time() - start_time
    return graph, latency, cb.total_cost

def query_graph_rag(graph, question):
    start_time = time.time()
    with get_openai_callback() as cb:
        entity = extract_main_entity(question)
        subgraph = traverse_graph(graph, entity, hop=2)
        context = textualize_subgraph(subgraph)
        ans = generate_answer(question, context)
    latency = time.time() - start_time
    return ans, latency, cb.total_cost

def main():
    print("=== BƯỚC 4: ĐÁNH GIÁ CHI TIẾT CHI PHÍ VÀ THỜI GIAN THỰC TẾ ===\n")
    
    file_path = "data/tech_company_corpus.txt"
    text = load_corpus(file_path)
    chunks = chunk_text(text)
    
    # 1. Setup and measure Indexing Cost & Time
    vector_store, flat_idx_time, flat_idx_cost = setup_flat_rag(chunks)
    graph, graph_idx_time, graph_idx_cost = setup_graph_rag(chunks)
    
    print("\n--- KẾT QUẢ ĐO LƯỜNG LÚC INDEXING ---")
    print(f"[Flat RAG] Thời gian: {flat_idx_time:.2f}s | Chi phí: ${flat_idx_cost:.6f}")
    print(f"[GraphRAG] Thời gian: {graph_idx_time:.2f}s | Chi phí: ${graph_idx_cost:.6f}")
    
    # 2. Benchmark Questions
    questions = [
        "Google được thành lập vào năm nào?",
        "Ai là người sáng lập ra Amazon?",
        "Trụ sở của Apple nằm ở đâu?",
        "Sản phẩm chính của Anthropic là gì?",
        "Microsoft phát triển hệ điều hành nào?",
        "DeepMind được thành lập bởi ai?",
        "Meta mua lại WhatsApp vào năm nào?",
        "Trụ sở của Microsoft nằm ở đâu?",
        "Sản phẩm nổi bật của OpenAI là gì?",
        "Instagram được tạo ra vào năm nào?",
        "Sản phẩm AlphaGo thuộc về công ty nào và công ty đó bị ai mua lại?",
        "Công ty mua lại Instagram được thành lập bởi ai?",
        "Sản phẩm nổi bật của công ty do Sam Altman thành lập là gì?",
        "Công ty mua lại GitHub được thành lập vào năm nào?",
        "Hai công ty nào có chung trụ sở tại San Francisco?",
        "Tom Preston-Werner đã thành lập công ty nào và công ty đó bị ai mua lại?",
        "Ai là người tạo ra sản phẩm được Meta mua lại vào năm 2012?",
        "Công ty do Demis Hassabis thành lập bị mua lại vào năm nào?",
        "Larry Page và Sergey Brin đã thành lập công ty nào và công ty đó mua lại YouTube năm nào?",
        "Công ty do Steve Jobs thành lập sản xuất những thiết bị gì?"
    ]
    
    results = []
    print("\n================== BẮT ĐẦU CHẠY BENCHMARK ==================")
    for i, q in enumerate(questions):
        print(f"\n[{i+1}/20] Đang xử lý: {q}")
        
        flat_ans, flat_time, flat_cost = query_flat_rag(vector_store, q)
        graph_ans, graph_time, graph_cost = query_graph_rag(graph, q)
        
        results.append({
            "STT": i + 1,
            "Câu hỏi": q,
            "Flat RAG - Trả lời": flat_ans,
            "GraphRAG - Trả lời": graph_ans,
            "Flat RAG - Time (s)": round(flat_time, 2),
            "GraphRAG - Time (s)": round(graph_time, 2),
            "Flat RAG - Cost ($)": round(flat_cost, 6),
            "GraphRAG - Cost ($)": round(graph_cost, 6)
        })
        print(f"  🔴 Flat RAG : {flat_ans} (Time: {flat_time:.2f}s, Cost: ${flat_cost:.6f})")
        print(f"  🟢 GraphRAG : {graph_ans} (Time: {graph_time:.2f}s, Cost: ${graph_cost:.6f})")

    # Lưu thêm 1 dòng tổng hợp cho phần Indexing vào file CSV
    results.append({
        "STT": "INDEXING",
        "Câu hỏi": "Chi phí lúc tạo Index (Đọc toàn bộ file text)",
        "Flat RAG - Trả lời": "-",
        "GraphRAG - Trả lời": "-",
        "Flat RAG - Time (s)": round(flat_idx_time, 2),
        "GraphRAG - Time (s)": round(graph_idx_time, 2),
        "Flat RAG - Cost ($)": round(flat_idx_cost, 6),
        "GraphRAG - Cost ($)": round(graph_idx_cost, 6)
    })

    df = pd.DataFrame(results)
    csv_file = "outputs/benchmark_with_metrics.csv"
    df.to_csv(csv_file, index=False, encoding="utf-8-sig")
    print(f"\n=> Đã lưu toàn bộ kết quả đo lường con số Thực tế ra file '{csv_file}'")
    print("Hoàn tất!")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("LỖI: Chưa cấu hình OPENAI_API_KEY")
    else:
        main()
