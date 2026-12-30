"""A title-only first chunk is joined to the text that follows it."""
from langchain_core.documents import Document

from app.pipeline.chuncking import Chuncking


def chunk_texts(*pages):
    documents = [Document(page_content=text, metadata={"page": i}) for i, text in enumerate(pages)]
    return [c.page_content for c in Chuncking().chunk_file(documents)]


def test_title_starts_the_first_chunk_and_is_not_repeated():
    chunks = chunk_texts("East Timor\n" + "word " * 400)

    assert chunks[0].startswith("East Timor\nword")
    assert sum("East Timor" in c for c in chunks) == 1


def test_only_a_title_on_the_same_page_is_joined():
    assert chunk_texts("Cover page", "Body text") == ["Cover page", "Body text"]
    assert chunk_texts("Title\nShort body") == ["Title\nShort body"]
