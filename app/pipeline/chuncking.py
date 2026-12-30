# Stage 1: Data Storage and Chunking
# - Chunking logic
# - Metadata extraction (Topics, Entities)
# - Prepare chunks for Vector Store
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langsmith import traceable
from typing import List

MAX_TITLE_LENGTH = 100


def join_title(chunks: List[Document]) -> List[Document]:
    """If the first chunk is only a title, put it at the start of the next chunk of the same page."""
    if len(chunks) < 2:
        return chunks
    title, body = chunks[:2]
    if len(title.page_content) > MAX_TITLE_LENGTH or title.metadata.get("page") != body.metadata.get("page"):
        return chunks
    body.page_content = f"{title.page_content}\n{body.page_content}"
    return chunks[1:]


class Chuncking():
    @traceable(name="Chuncking Init", run_type="tool")
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    @traceable(name="Chunking Stage", run_type="tool")
    def chunk_file(self, pages:List[Document]) -> List[Document]:
        
        chunks = join_title(self.splitter.split_documents(pages))

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i

        return chunks
