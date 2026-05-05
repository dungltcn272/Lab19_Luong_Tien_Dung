import networkx as nx
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class MainEntity(BaseModel):
    entity: str = Field(description="Tên thực thể chính được nhắc đến trong câu hỏi")

def extract_main_entity(question: str) -> str:
    """
    Sử dụng LLM để tìm thực thể chính trong câu hỏi.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(MainEntity)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Bạn là chuyên gia trích xuất thông tin. Trích xuất duy nhất một thực thể quan trọng nhất (tên công ty, tên người, sản phẩm...) từ câu hỏi sau. Chú ý giữ nguyên cấu trúc viết hoa."),
        ("user", "Câu hỏi: {question}")
    ])
    
    try:
        result = (prompt | structured_llm).invoke({"question": question})
        return result.entity if result else ""
    except Exception as e:
        print(f"Lỗi khi trích xuất thực thể: {e}")
        return ""

def traverse_graph(graph: nx.DiGraph, entity: str, hop: int = 2) -> nx.DiGraph:
    """
    Duyệt đồ thị (BFS) từ node thực thể chính với số bước (hop) cho trước.
    Sử dụng ego_graph để lấy cả các node đi vào và đi ra khỏi thực thể đích.
    """
    # Nếu thực thể không tồn tại trong graph thì trả về đồ thị rỗng
    if entity not in graph.nodes():
        # Thử tìm kiếm mờ (case-insensitive)
        matches = [n for n in graph.nodes() if str(n).lower() == entity.lower()]
        if matches:
            entity = matches[0]
        else:
            return nx.DiGraph()
            
    # Lấy subgraph xung quanh node đích với bán kính là 'hop'
    subgraph = nx.ego_graph(graph, entity, radius=hop, undirected=True)
    return subgraph

def textualize_subgraph(subgraph: nx.DiGraph) -> str:
    """
    Gộp các thông tin từ subgraph thành một đoạn văn bản (context) để đưa vào LLM.
    """
    if subgraph.number_of_nodes() == 0:
        return "Không có thông tin nào trong cơ sở dữ liệu đồ thị."
        
    sentences = []
    for u, v, data in subgraph.edges(data=True):
        relation = data.get('relation', 'RELATED_TO')
        # Format thành câu khẳng định đơn giản
        sentences.append(f"{u} {relation} {v}.")
        
    return " ".join(sentences)
