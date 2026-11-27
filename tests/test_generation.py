from app.rag.generation import RAGGenerator


class FakeModel:

    def __init__(self, model_name, answer):
        self.model_name = model_name
        self.answer = answer
        self.calls = 0

    def generate(self, query):
        self.calls += 1

        return {
            "model": self.model_name,
            "answer": self.answer,
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30
        }


class TemporaryUnavailableModel(FakeModel):

    def generate(self, query):
        self.calls += 1

        raise RuntimeError(
            "Error code: 503 - service_unavailable"
        )


def create_test_rag(
    small_answer=(
        "Machine learning enables computers "
        "to learn patterns from data."
    ),
    large_answer=(
        "Machine learning is a branch of "
        "artificial intelligence."
    )
):
    rag = RAGGenerator(
        chunk_size=10,
        overlap=2,
        similarity_threshold=0.5,
        top_k=3
    )

    small_model = FakeModel(
        "gemini-3.5-flash-lite",
        small_answer
    )

    large_model = FakeModel(
        "gemini-3.6-flash",
        large_answer
    )

    rag.router.small_model = small_model
    rag.router.large_model = large_model

    return rag


def test_rag_generation():

    rag = create_test_rag()

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["answer"].startswith(
        "Machine learning"
    )

    assert result["sources"]

    assert result["model"] == (
        "gemini-3.5-flash-lite"
    )

    assert result["model_type"] == "small"

    assert result["grounded"] is True

    assert result["quality_fallback"] is False

    assert result["availability_fallback"] is False


def test_rag_routes_simple_query_to_small_model():

    rag = create_test_rag()

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["model_type"] == "small"

    assert result["model"] == (
        "gemini-3.5-flash-lite"
    )

    assert result["quality_fallback"] is False

    assert result["availability_fallback"] is False


def test_rag_routes_complex_query_to_large_model():

    rag = create_test_rag()

    result = rag.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "large"

    assert result["model"] == (
        "gemini-3.6-flash"
    )

    assert result["quality_fallback"] is False

    assert result["availability_fallback"] is False


def test_small_model_ungrounded_answer_falls_back_to_large_model():

    rag = create_test_rag(
        small_answer=(
            "The capital of France is Paris "
            "and it has a famous tower."
        ),
        large_answer=(
            "Machine learning is a branch of "
            "artificial intelligence."
        )
    )

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["model_type"] == "large"

    assert result["model"] == (
        "gemini-3.6-flash"
    )

    assert result["quality_fallback"] is True

    assert result["availability_fallback"] is False

    assert result["grounded"] is True

    assert result["answer"].startswith(
        "Machine learning"
    )


def test_fallback_combines_token_usage():

    rag = create_test_rag(
        small_answer=(
            "The capital of France is Paris."
        ),
        large_answer=(
            "Machine learning is a branch of "
            "artificial intelligence."
        )
    )

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["quality_fallback"] is True

    assert result["input_tokens"] == 20

    assert result["output_tokens"] == 40

    assert result["total_tokens"] == 60


def test_large_model_ungrounded_answer_is_returned_without_retry():

    rag = create_test_rag(
        small_answer=(
            "The capital of France is Paris."
        ),
        large_answer=(
            "The tallest mountain is Mount Everest."
        )
    )

    result = rag.generate(
        "What is machine learning?"
    )

    assert result["model_type"] == "large"

    assert result["model"] == (
        "gemini-3.6-flash"
    )

    assert result["quality_fallback"] is True

    assert result["availability_fallback"] is False

    assert result["grounded"] is False

    assert rag.router.small_model.calls == 1

    assert rag.router.large_model.calls == 1


def test_rag_complex_query_falls_back_to_small_model_when_budget_is_exceeded():

    rag = create_test_rag()

    rag.budget_controller.request_budget_usd = 0.001

    result = rag.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "small"

    assert result["model"] == (
        "gemini-3.5-flash-lite"
    )

    assert result["budget_allowed"] is False

    assert result["availability_fallback"] is False


def test_rag_complex_query_uses_large_model_when_budget_allows():

    rag = create_test_rag()

    rag.budget_controller.request_budget_usd = 0.01

    result = rag.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "large"

    assert result["model"] == (
        "gemini-3.6-flash"
    )

    assert result["budget_allowed"] is True

    assert result["availability_fallback"] is False


def test_large_model_503_falls_back_to_small_model():

    rag = create_test_rag()

    unavailable_large_model = TemporaryUnavailableModel(
        "gemini-3.6-flash",
        ""
    )

    rag.router.large_model = unavailable_large_model

    result = rag.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "small"

    assert result["model"] == (
        "gemini-3.5-flash-lite"
    )

    assert result["availability_fallback"] is True

    assert result["quality_fallback"] is False

    assert rag.router.small_model.calls == 1

    assert rag.router.large_model.calls == 1