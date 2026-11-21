from app.llm.small_model import SmallModel
from app.llm.large_model import LargeModel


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
        large_model=None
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

        return score

    def route(self, query):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        complexity = self.calculate_complexity(query)

        if complexity >= self.complexity_threshold:

            model = self.large_model
            model_type = "large"

        else:

            model = self.small_model
            model_type = "small"

        return {
            "model_type": model_type,
            "model": model,
            "complexity_score": complexity,
            "threshold": self.complexity_threshold,
        }

    def generate(self, query):

        routing_result = self.route(query)

        response = routing_result["model"].generate(query)

        return {
            **response,
            "model_type": routing_result["model_type"],
            "complexity_score": (
                routing_result["complexity_score"]
            ),
        }