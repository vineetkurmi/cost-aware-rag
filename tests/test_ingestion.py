
import pytest
from app.rag.ingestion import DocumentIngestion
from app.rag.ingestion import DocumentLoader, TextChunker


def test_load_documents():

    loader = DocumentLoader()

    documents = loader.load_documents()

    assert len(documents) > 0

    document = documents[0]

    assert "content" in document
    assert "metadata" in document

    assert document["metadata"]["source"] == "ml_basics.txt"

    print("Loaded document successfully!")
    print("Content:", document["content"])


def test_chunk_size():

    chunker = TextChunker(
        chunk_size=5,
        overlap=1
    )

    text = "one two three four five six seven eight"

    chunks = chunker.split_text(text)

    assert len(chunks[0].split()) == 5
    assert len(chunks[1].split()) == 4


def test_chunk_overlap():

    chunker = TextChunker(
        chunk_size=5,
        overlap=2
    )

    text = "one two three four five six seven eight"

    chunks = chunker.split_text(text)

    first_chunk = chunks[0].split()
    second_chunk = chunks[1].split()

    assert first_chunk[-2:] == second_chunk[:2]


def test_invalid_overlap():

    with pytest.raises(ValueError):

        TextChunker(
            chunk_size=5,
            overlap=5
        )
def test_document_ingestion():

    pipeline = DocumentIngestion(
        chunk_size=10,
        overlap=2
    )

    chunks = pipeline.ingest()

    assert len(chunks) > 0

    for chunk in chunks:
        assert "content" in chunk
        assert "metadata" in chunk
        assert "source" in chunk["metadata"]
        assert "chunk_id" in chunk["metadata"]

    print("Ingestion pipeline working!")
    print("Total chunks:", len(chunks))
    print("First chunk:", chunks[0])