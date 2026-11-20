
from pathlib import Path


class DocumentLoader:

    def __init__(self, documents_dir="data/documents"):

        project_root = Path(__file__).resolve().parents[2]

        self.documents_dir = project_root / documents_dir

    def load_documents(self):

        documents = []

        for file_path in sorted(self.documents_dir.glob("*.txt")):

            content = file_path.read_text(
                encoding="utf-8"
            )

            if not content.strip():
                continue

            documents.append({
                "content": content,
                "metadata": {
                    "source": file_path.name
                }
            })

        return documents


class TextChunker:

    def __init__(self, chunk_size=100, overlap=20):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap

    def split_text(self, text):

        words = text.split()

        chunks = []

        start = 0

        while start < len(words):

            end = start + self.chunk_size

            chunk_words = words[start:end]

            chunk = " ".join(chunk_words)

            chunks.append(chunk)

            start += self.chunk_size - self.overlap

        return chunks


class DocumentIngestion:

    def __init__(
        self,
        documents_dir="data/documents",
        chunk_size=100,
        overlap=20
    ):

        self.loader = DocumentLoader(documents_dir)

        self.chunker = TextChunker(
            chunk_size=chunk_size,
            overlap=overlap
        )

    def ingest(self):

        documents = self.loader.load_documents()

        all_chunks = []

        for document in documents:

            chunks = self.chunker.split_text(
                document["content"]
            )

            for index, chunk in enumerate(chunks):

                all_chunks.append({
                    "content": chunk,
                    "metadata": {
                        **document["metadata"],
                        "chunk_id": index
                    }
                })

        return all_chunks
