import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdf(path: str) -> list[str]:
    doc = fitz.open(path)
    text = "".join([page.get_text() for page in doc])
    doc.close()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )
    return splitter.split_text(text)
