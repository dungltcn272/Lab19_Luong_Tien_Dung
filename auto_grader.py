import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv

load_dotenv()

class Score(BaseModel):
    flat_rag_score: int = Field(description="Điểm của Flat RAG (1 nếu đúng và đủ ý, 0 nếu sai, ảo giác hoặc không tìm thấy)")
    graph_rag_score: int = Field(description="Điểm của GraphRAG (1 nếu đúng và đủ ý, 0 nếu sai, ảo giác hoặc không tìm thấy)")
    reason: str = Field(description="Giải thích ngắn gọn lý do cho điểm")

def grade_answers(file_path="outputs/benchmark_with_metrics.csv"):
    if not os.path.exists(file_path):
        print(f"Không tìm thấy file {file_path}. Vui lòng chạy evaluation.py trước.")
        return
        
    df = pd.read_csv(file_path)
    
    # Sử dụng LLM làm Giám khảo (LLM-as-a-judge)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(Score)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Bạn là một giám khảo chấm điểm khách quan. Dựa vào kiến thức thực tế, hãy chấm điểm xem 2 hệ thống AI trả lời câu hỏi có đúng và đủ ý hay không. Chỉ cho 1 điểm nếu trả lời đúng, 0 điểm nếu trả lời sai, bị ảo giác hoặc 'không tìm thấy thông tin'."),
        ("user", "Câu hỏi: {question}\n\nTrả lời của Flat RAG: {flat_ans}\n\nTrả lời của GraphRAG: {graph_ans}")
    ])
    
    chain = prompt | structured_llm
    
    flat_total = 0
    graph_total = 0
    
    print("=== HỆ THỐNG CHẤM ĐIỂM TỰ ĐỘNG (LLM-AS-A-JUDGE) ===")
    print("Đang chấm điểm 20 câu hỏi...\n")
    
    for index, row in df.iterrows():
        try:
            result = chain.invoke({
                "question": row['Câu hỏi'],
                "flat_ans": row['Flat RAG'],
                "graph_ans": row['GraphRAG']
            })
            flat_total += result.flat_rag_score
            graph_total += result.graph_rag_score
            
            print(f"[Câu {row['STT']}] Flat RAG: {result.flat_rag_score}/1 | GraphRAG: {result.graph_rag_score}/1")
            print(f"   -> Nhận xét: {result.reason}\n")
        except Exception as e:
            print(f"[Câu {row['STT']}] Lỗi khi chấm điểm: {e}")
            
    print("==================================================")
    print("TỔNG KẾT ĐIỂM SỐ CUỐI CÙNG:")
    print(f"🔴 Flat RAG : {flat_total}/20 điểm")
    print(f"🟢 GraphRAG : {graph_total}/20 điểm")
    print("==================================================")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("LỖI: Chưa cấu hình OPENAI_API_KEY trong file .env")
    else:
        grade_answers()
