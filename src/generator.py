from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

def generate_answer(question: str, context: str) -> str:
    """
    Gửi câu hỏi và đoạn context (được trích xuất từ GraphRAG) tới LLM để tạo câu trả lời cuối cùng.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Bạn là một trợ lý AI hỗ trợ trả lời câu hỏi dựa trên DỮ LIỆU ĐƯỢC CUNG CẤP. "
                   "Hãy dựa hoàn toàn vào 'Ngữ cảnh' bên dưới để trả lời.\n"
                   "Nếu trong ngữ cảnh không có thông tin, hãy trả lời 'Tôi không tìm thấy thông tin này trong cơ sở dữ liệu' và tuyệt đối không tự bịa ra câu trả lời.\n"
                   "Bạn có thể dịch các mối quan hệ tiếng Anh sang tiếng Việt cho câu trả lời tự nhiên hơn (ví dụ: FOUNDED_BY -> được thành lập bởi, LOCATED_IN -> có trụ sở tại).\n\n"
                   "Ngữ cảnh:\n{context}"),
        ("user", "{question}")
    ])
    
    try:
        chain = prompt | llm
        result = chain.invoke({"question": question, "context": context})
        return result.content
    except Exception as e:
        return f"Đã xảy ra lỗi khi sinh câu trả lời: {e}"
