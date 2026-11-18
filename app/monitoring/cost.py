
class CostTracker:

    def __init__(self, input_price_per_million, output_price_per_million):

        self.input_price = input_price_per_million
        self.output_price = output_price_per_million

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0

        self.total_saved_cost = 0.0

    def calculate_cost(self, input_tokens, output_tokens):

        input_cost = (
            input_tokens / 1_000_000
        ) * self.input_price

        output_cost = (
            output_tokens / 1_000_000
        ) * self.output_price

        return input_cost + output_cost

    def record_usage(self, input_tokens, output_tokens):

        cost = self.calculate_cost(
            input_tokens,
            output_tokens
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
            "estimated_saved_cost": round(self.total_saved_cost, 8)
        }
