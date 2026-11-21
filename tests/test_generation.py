from app.rag.generation import RAGGenerator


class FakeModel:

    def __init__(self, model_name):
        self.model_name = model_name

    def generate(self, query):

        return {
            "model": self.model_name,
            "answer": f"Fake response for: {query}",
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30
        }


def create_test_rag():

    rag = RAGGenerator(
        chunk_size=10,
        overlap=2,
        similarity_threshold=0.5,
        top_k=3
    )

    rag.router.small_model = FakeModel("small-model")
    rag.router.large_model = FakeModel("large-model")

    return rag


def test_rag_generation():

    rag = create_test_rag()

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["answer"].startswith("Fake response")
    assert result["sources"]
    assert result["model"] == "small-model"
    assert result["model_type"] == "small"


def test_rag_routes_simple_query_to_small_model():

    rag = create_test_rag()

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["model_type"] == "small"
    assert result["model"] == "small-model"


def test_rag_routes_complex_query_to_large_model():

    rag = create_test_rag()

    result = rag.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "large"
    assert result["model"] == "large-model"