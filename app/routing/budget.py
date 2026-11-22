class BudgetController:

    def __init__(
        self,
        model_pricing,
        request_budget_usd=0.01
    ):
        if not model_pricing:
            raise ValueError(
                "Model pricing cannot be empty."
            )

        if request_budget_usd <= 0:
            raise ValueError(
                "Request budget must be positive."
            )

        self.model_pricing = model_pricing
        self.request_budget_usd = request_budget_usd

    def estimate_cost(
        self,
        input_tokens,
        output_tokens,
        model
    ):
        if model not in self.model_pricing:
            raise ValueError(
                f"Pricing not configured for model: {model}"
            )

        pricing = self.model_pricing[model]

        input_cost = (
            input_tokens / 1_000_000
        ) * pricing["input"]

        output_cost = (
            output_tokens / 1_000_000
        ) * pricing["output"]

        return input_cost + output_cost

    def can_afford(
        self,
        input_tokens,
        output_tokens,
        model
    ):
        estimated_cost = self.estimate_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model
        )

        return estimated_cost <= self.request_budget_usd

    def get_budget_status(
        self,
        input_tokens,
        output_tokens,
        model
    ):
        estimated_cost = self.estimate_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model
        )

        return {
            "model": model,
            "estimated_cost_usd": round(
                estimated_cost,
                8
            ),
            "request_budget_usd": round(
                self.request_budget_usd,
                8
            ),
            "within_budget": (
                estimated_cost
                <= self.request_budget_usd
            )
        }