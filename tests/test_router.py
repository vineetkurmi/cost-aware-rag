import pytest

from app.routing.router import QueryRouter
from app.routing.budget import BudgetController


class FakeModel:

    def __init__(self, model_name):
        self.model_name = model_name
        self.calls = 0

    def generate(self, query):

        self.calls += 1

        return {
            "model": self.model_name,
            "answer": "Fake answer",
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30
        }


MODEL_PRICING = {
    "small-model": {
        "input": 0.30,
        "output": 2.50
    },
    "large-model": {
        "input": 0.75,
        "output": 3.75
    }
}


def create_router(
    budget_controller=None
):

    return QueryRouter(
        small_model=FakeModel("small-model"),
        large_model=FakeModel("large-model"),
        budget_controller=budget_controller
    )


def test_simple_query_routes_to_small_model():

    router = create_router()

    result = router.route(
        "What is machine learning?"
    )

    assert result["model_type"] == "small"
    assert result["model"].model_name == "small-model"


def test_complex_query_routes_to_large_model():

    router = create_router()

    result = router.route(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "large"
    assert result["model"].model_name == "large-model"


def test_long_query_increases_complexity():

    router = create_router()

    result = router.route(
        "Explain machine learning and describe "
        "how supervised learning works with examples "
        "from real world applications."
    )

    assert result["complexity_score"] >= 1


def test_empty_query_raises_error():

    router = create_router()

    with pytest.raises(ValueError):
        router.route("")


def test_custom_threshold():

    router = QueryRouter(
        complexity_threshold=1,
        small_model=FakeModel("small-model"),
        large_model=FakeModel("large-model")
    )

    result = router.route(
        "Compare supervised and unsupervised learning."
    )

    assert result["model_type"] == "large"


def test_router_generate_uses_small_model():

    router = create_router()

    result = router.generate(
        "What is machine learning?"
    )

    assert result["model"] == "small-model"
    assert result["model_type"] == "small"
    assert result["budget_allowed"] is True


def test_router_generate_uses_large_model():

    router = create_router()

    result = router.generate(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model"] == "large-model"
    assert result["model_type"] == "large"
    assert result["budget_allowed"] is True


def test_complex_query_falls_back_to_small_model_when_budget_is_exceeded():

    budget_controller = BudgetController(
        model_pricing=MODEL_PRICING,
        request_budget_usd=0.001
    )

    router = create_router(
        budget_controller=budget_controller
    )

    result = router.route(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "small"
    assert result["model"].model_name == "small-model"
    assert result["budget_allowed"] is False


def test_complex_query_keeps_large_model_when_budget_allows():

    budget_controller = BudgetController(
        model_pricing=MODEL_PRICING,
        request_budget_usd=0.01
    )

    router = create_router(
        budget_controller=budget_controller
    )

    result = router.route(
        "Compare supervised and unsupervised learning "
        "and explain their advantages and disadvantages."
    )

    assert result["model_type"] == "large"
    assert result["model"].model_name == "large-model"
    assert result["budget_allowed"] is True