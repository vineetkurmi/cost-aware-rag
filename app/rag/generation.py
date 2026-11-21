from app.rag.retrieval import Retriever
from app.routing.router import QueryRouter


class RAGGenerator:

    def __init__(
        self,
        documents_dir="data/documents",
        chunk_size=100,
        overlap=20,
        similarity_threshold=0.5,
        top_k=3
    ):

        self.retriever = Retriever(
            documents_dir=documents_dir,
            chunk_size=chunk_size,
            overlap=overlap
        )

        self.router = QueryRouter()

        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

        # Build the document index once
        self.retriever.build_index()

    def build_context(self, results):

        context_parts = []

        for result in results:
            context_parts.append(
                result["content"]
            )

        return "\n\n".join(context_parts)

    def generate(self, query):

        results = self.retriever.search(
            query=query,
            top_k=self.top_k,
            similarity_threshold=self.similarity_threshold
        )

        if not results:

            return {
                "answer": (
                    "I could not find relevant information "
                    "in the provided documents."
                ),
                "sources": [],
                "model": None,
                "model_type": None,
                "complexity_score": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }

        context = self.build_context(results)

        prompt = f"""
Answer the user's question using the provided context.

Context:
{context}

User Question:
{query}

Answer:
"""

        routing_result = self.router.route(query)

        response = routing_result["model"].generate(
            prompt
        )

        return {
            "answer": response["answer"],
            "sources": results,
            "model": response["model"],
            "model_type": routing_result["model_type"],
            "complexity_score": (
                routing_result["complexity_score"]
            ),
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }