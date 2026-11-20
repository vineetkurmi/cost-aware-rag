from app.rag.ingestion import DocumentIngestion
from app.embeddings.embedder import Embedder


class Retriever:

    def __init__(
        self,
        documents_dir="data/documents",
        chunk_size=100,
        overlap=20
    ):

        self.ingestion = DocumentIngestion(
            documents_dir=documents_dir,
            chunk_size=chunk_size,
            overlap=overlap
        )

        self.embedder = Embedder()

        self.chunks = []
        self.embeddings = []

    def build_index(self):

        self.chunks = self.ingestion.ingest()

        self.embeddings = []

        for chunk in self.chunks:

            embedding = self.embedder.encode(
                chunk["content"]
            )

            self.embeddings.append(embedding)

        return self.chunks, self.embeddings

    def search(
        self,
        query,
        top_k=3,
        similarity_threshold=0.5
    ):

        query_embedding = self.embedder.encode(query)

        results = []

        for chunk, embedding in zip(
            self.chunks,
            self.embeddings
        ):

            similarity = self.embedder.similarity(
                query_embedding,
                embedding
            )

            if similarity >= similarity_threshold:

                results.append({
                    "content": chunk["content"],
                    "metadata": chunk["metadata"],
                    "similarity": similarity
                })

        results.sort(
            key=lambda result: result["similarity"],
            reverse=True
        )

        return results[:top_k]