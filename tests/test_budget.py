import pytest

from app.routing.budget import BudgetController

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


def create_controller(budget=0.01):

    return BudgetController(
        model_pricing=MODEL_PRICING,
        request_budget_usd=budget
    )


def test_estimate_cost():

    controller = create_controller()

    cost = controller.estimate_cost(
        input_tokens=1000,
        output_tokens=1000,
        model="small-model"
    )

    expected = (
        (1000 / 1_000_000) * 0.30
        + (1000 / 1_000_000) * 2.50
    )

    assert cost == pytest.approx(expected)


def test_large_model_costs_more():

    controller = create_controller()

    small_cost = controller.estimate_cost(
        input_tokens=1000,
        output_tokens=1000,
        model="small-model"
    )

    large_cost = controller.estimate_cost(
        input_tokens=1000,
        output_tokens=1000,
        model="large-model"
    )

    assert large_cost > small_cost


def test_model_is_within_budget():

    controller = create_controller(
        budget=0.01
    )

    result = controller.can_afford(
        input_tokens=1000,
        output_tokens=1000,
        model="small-model"
    )

    assert result is True


def test_model_exceeds_budget():

    controller = create_controller(
        budget=0.001
    )

    result = controller.can_afford(
        input_tokens=1000,
        output_tokens=1000,
        model="large-model"
    )

    assert result is False


def test_budget_status():

    controller = create_controller(
        budget=0.01
    )

    result = controller.get_budget_status(
        input_tokens=1000,
        output_tokens=1000,
        model="small-model"
    )

    assert result["model"] == "small-model"
    assert result["within_budget"] is True
    assert result["estimated_cost_usd"] > 0
    assert result["request_budget_usd"] == 0.01


def test_empty_pricing_raises_error():

    with pytest.raises(ValueError):

        BudgetController(
            model_pricing={},
            request_budget_usd=0.01
        )


def test_invalid_budget_raises_error():

    with pytest.raises(ValueError):

        BudgetController(
            model_pricing=MODEL_PRICING,
            request_budget_usd=0
        )


def test_unknown_model_raises_error():

    controller = create_controller()

    with pytest.raises(ValueError):

        controller.estimate_cost(
            input_tokens=1000,
            output_tokens=1000,
            model="unknown-model"
        )