from app.llm.small_model import SmallModel
from app.llm.large_model import LargeModel
from app.routing.budget import BudgetController


class QueryRouter:

    COMPLEX_KEYWORDS = {
        "compare",
        "analyze",
        "analysis",
        "evaluate",
        "derive",
        "prove",
        "explain why",
        "tradeoff",
        "trade-offs",
        "advantages and disadvantages",
        "pros and cons",
    }

    def __init__(
        self,
        complexity_threshold=2,
        small_model=None,
        large_model=None,
        budget_controller=None
    ):
        if complexity_threshold <= 0:
            raise ValueError(
                "Complexity threshold must be positive."
            )

        self.complexity_threshold = complexity_threshold

        self.small_model = (
            small_model
            if small_model is not None
            else SmallModel()
        )

        self.large_model = (
            large_model
            if large_model is not None
            else LargeModel()
        )

        self.budget_controller = budget_controller

    def calculate_complexity(self, query):
        query_lower = query.lower().strip()
        score = 0

        if len(query_lower.split()) >= 12:
            score += 1

        if query_lower.count("?") > 1:
            score += 1

        for keyword in self.COMPLEX_KEYWORDS:
            if keyword in query_lower:
                score += 1

        multi_concept_patterns = [
            "difference between",
            "differences between",
            "different from",
            "different than",
            "strengths and weaknesses",
            "advantages and limitations",
            "benefits and limitations",
            "trade-offs between",
            "tradeoffs between",
        ]

        if any(
            pattern in query_lower
            for pattern in multi_concept_patterns
        ):
            score += 1

        return score

    def route(self, query):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        complexity = self.calculate_complexity(query)

        if complexity >= self.complexity_threshold:
            selected_model = self.large_model
            model_type = "large"
        else:
            selected_model = self.small_model
            model_type = "small"

        budget_allowed = True

        if (
            model_type == "large"
            and self.budget_controller is not None
        ):
            budget_allowed = self.budget_controller.can_afford(
                input_tokens=1000,
                output_tokens=1000,
                model=selected_model.model_name
            )

            if not budget_allowed:
                selected_model = self.small_model
                model_type = "small"

        return {
            "model_type": model_type,
            "model": selected_model,
            "complexity_score": complexity,
            "threshold": self.complexity_threshold,
            "budget_allowed": budget_allowed
        }

    def generate(self, query):

        routing_result = self.route(query)

        response = routing_result["model"].generate(
            query
        )

        return {
            **response,
            "model_type": routing_result["model_type"],
            "complexity_score": (
                routing_result["complexity_score"]
            ),
            "budget_allowed": (
                routing_result["budget_allowed"]
            )
        }