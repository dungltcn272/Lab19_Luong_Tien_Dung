import os

def load_corpus(file_path: str) -> str:
    """
    Load dữ liệu từ file văn bản.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text: str) -> list[str]:
    """
    Cắt nhỏ văn bản thành các câu để LLM dễ xử lý và tránh miss thông tin.
    """
    # Tách văn bản theo dấu chấm để tạo các câu, bỏ các câu quá ngắn
    sentences = [s.strip() + "." for s in text.split(".") if len(s.strip()) > 5]
    return sentences
