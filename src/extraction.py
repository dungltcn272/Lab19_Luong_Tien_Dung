from typing import List, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# Định nghĩa cấu trúc output bằng Pydantic để bắt LLM trả về đúng chuẩn JSON
class Triple(BaseModel):
    subject: str = Field(description="Thực thể 1 (Subject)")
    predicate: str = Field(description="Mối quan hệ (Predicate). Nên in hoa, ví dụ: FOUNDED_BY, HAS_PRODUCT, ACQUIRED, LOCATED_IN")
    object_: str = Field(description="Thực thể 2 (Object)", alias="object")

class Triples(BaseModel):
    triples: List[Triple] = Field(description="Danh sách các bộ ba quan hệ")

def extract_triples(text_chunk: str) -> List[Tuple[str, str, str]]:
    """
    Sử dụng Langchain & OpenAI LLM để trích xuất các bộ ba (Subject, Predicate, Object).
    """
    # Khởi tạo LLM. Sử dụng GPT-4o-mini hoặc gpt-3.5-turbo (yêu cầu cấu hình OPENAI_API_KEY trong file .env)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Ép LLM trả kết quả theo chuẩn JSON của Pydantic class Triples
    structured_llm = llm.with_structured_output(Triples)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Bạn là một chuyên gia xây dựng đồ thị tri thức (Knowledge Graph). "
                   "Nhiệm vụ của bạn là đọc văn bản người dùng cung cấp và trích xuất tất cả các mối quan hệ dưới dạng các bộ ba (Subject, Predicate, Object). "
                   "Lưu ý quan trọng:\n"
                   "- Predicate (Mối quan hệ) phải luôn viết IN HOA và dùng tiếng Anh (ví dụ: FOUNDED_BY, LOCATED_IN, HAS_PRODUCT, ACQUIRED, FOUNDED_IN).\n"
                   "- Subject và Object là tên thực thể hoặc thông tin, có thể giữ nguyên ngôn ngữ gốc (ví dụ: 'OpenAI', 'Sam Altman', '2015')."),
        ("user", "Văn bản:\n{text}")
    ])
    
    chain = prompt | structured_llm
    
    try:
        result = chain.invoke({"text": text_chunk})
        if result and result.triples:
            # Chuyển đổi từ Pydantic object sang Tuple
            return [(t.subject, t.predicate, t.object_) for t in result.triples]
        return []
    except Exception as e:
        print(f"Lỗi khi trích xuất đoạn văn bản: '{text_chunk}' - Lỗi: {e}")
        return []
