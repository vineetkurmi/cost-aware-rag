from app.rag.retrieval import Retriever
from app.llm.gemini_client import GeminiClient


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

        self.llm = GeminiClient()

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

        # Step 1: Retrieve relevant chunks
        results = self.retriever.search(
            query=query,
            top_k=self.top_k,
            similarity_threshold=self.similarity_threshold
        )

        # Step 2: Check whether relevant context exists
        if not results:

            return {
                "answer": "I could not find relevant information in the provided documents.",
                "sources": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }

        # Step 3: Build context
        context = self.build_context(results)

        # Step 4: Create prompt
        prompt = f"""
You are a helpful question-answering assistant.

Answer the user's question using only the provided context.

If the answer cannot be determined from the context, say that the information is not available in the provided documents.

Context:
{context}

User Question:
{query}

Answer:
"""

        # Step 5: Send prompt to Gemini
        response = self.llm.generate(prompt)

        # Step 6: Return answer + retrieval information
        return {
            "answer": response["answer"],
            "sources": results,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }