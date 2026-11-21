class CostTracker:

    def __init__(self, model_pricing):

        if not model_pricing:
            raise ValueError("Model pricing cannot be empty.")

        self.model_pricing = model_pricing

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0

        self.total_saved_cost = 0.0

    def calculate_cost(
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

    def record_usage(
        self,
        input_tokens,
        output_tokens,
        model
    ):

        cost = self.calculate_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model
        )

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost += cost

        return cost

    def record_saved_cost(self, estimated_cost):

        self.total_saved_cost += estimated_cost

    def get_cost_metrics(self):

        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_api_cost": round(self.total_cost, 8),
            "estimated_saved_cost": round(
                self.total_saved_cost,
                8
            )
        }