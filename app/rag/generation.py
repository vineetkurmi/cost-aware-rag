from app.rag.retrieval import Retriever
from app.routing.router import QueryRouter
from app.rag.quality import QualityController


class RAGGenerator:

    def __init__(
        self,
        documents_dir="data/documents",
        chunk_size=100,
        overlap=20,
        similarity_threshold=0.5,
        top_k=3,
        grounding_threshold=0.50
    ):
        self.retriever = Retriever(
            documents_dir=documents_dir,
            chunk_size=chunk_size,
            overlap=overlap
        )

        self.router = QueryRouter()

        self.quality_controller = QualityController(
            grounding_threshold=grounding_threshold
        )

        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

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
                "grounding_score": 0.0,
                "grounded": False,
                "quality_fallback": False,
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

        quality_result = self.quality_controller.evaluate(
            answer=response["answer"],
            context=context
        )

        total_input_tokens = response["input_tokens"]
        total_output_tokens = response["output_tokens"]
        quality_fallback = False

        final_model = response["model"]
        final_model_type = routing_result["model_type"]
        final_complexity_score = routing_result[
            "complexity_score"
        ]

        final_quality_result = quality_result

        if (
            not quality_result["grounded"]
            and routing_result["model_type"] == "small"
        ):

            large_model = self.router.large_model

            large_response = large_model.generate(
                prompt
            )

            large_quality_result = (
                self.quality_controller.evaluate(
                    answer=large_response["answer"],
                    context=context
                )
            )

            total_input_tokens += (
                large_response["input_tokens"]
            )

            total_output_tokens += (
                large_response["output_tokens"]
            )

            quality_fallback = True

            final_model = large_response["model"]
            final_model_type = "large"

            response = large_response

            final_quality_result = large_quality_result

        total_tokens = (
            total_input_tokens
            + total_output_tokens
        )

        return {
            "answer": response["answer"],
            "sources": results,
            "model": final_model,
            "model_type": final_model_type,
            "complexity_score": final_complexity_score,
            "grounding_score": final_quality_result[
                "grounding_score"
            ],
            "grounded": final_quality_result[
                "grounded"
            ],
            "quality_fallback": quality_fallback,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_tokens
        }