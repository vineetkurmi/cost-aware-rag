from app.routing.router import QueryRouter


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


def create_test_router():

    return QueryRouter(
        small_model=FakeModel("small-model"),
        large_model=FakeModel("large-model")
    )


def test_simple_query_routes_to_small_model():

    router = create_test_router()

    result = router.route(
        "What is machine learning?"
    )

    assert result["model_type"] == "small"
    assert result["model_type"] != "large"
    assert result["complexity_score"] < result["threshold"]


def test_complex_query_routes_to_large_model():

    router = create_test_router()

    result = router.route(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "large"
    assert result["model_type"] != "small"
    assert result["complexity_score"] >= result["threshold"]


def test_long_query_increases_complexity():

    router = create_test_router()

    short_query = "What is machine learning?"

    long_query = (
        "What is machine learning and how does it work "
        "with supervised and unsupervised learning methods "
        "in practical applications?"
    )

    short_score = router.calculate_complexity(short_query)
    long_score = router.calculate_complexity(long_query)

    assert long_score > short_score


def test_empty_query_raises_error():

    router = create_test_router()

    try:
        router.route("")
        assert False
    except ValueError as e:
        assert str(e) == "Query cannot be empty."


def test_custom_threshold():

    router = QueryRouter(
        complexity_threshold=1,
        small_model=FakeModel("small-model"),
        large_model=FakeModel("large-model")
    )

    result = router.route(
        "Compare machine learning models."
    )

    assert result["threshold"] == 1
    assert result["model_type"] == "large"


def test_router_generate_uses_small_model():

    router = create_test_router()

    result = router.generate(
        "What is machine learning?"
    )

    assert result["model"] == "small-model"
    assert result["model_type"] == "small"
    assert result["input_tokens"] == 10
    assert result["output_tokens"] == 20
    assert result["total_tokens"] == 30


def test_router_generate_uses_large_model():

    router = create_test_router()

    result = router.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model"] == "large-model"
    assert result["model_type"] == "large"
    assert result["input_tokens"] == 10
    assert result["output_tokens"] == 20
    assert result["total_tokens"] == 30