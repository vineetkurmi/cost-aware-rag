import re


class QualityController:

    STOP_WORDS = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "and",
        "or",
        "in",
        "on",
        "for",
        "with",
        "from",
        "that",
        "this",
        "it",
        "as",
        "by",
        "at",
        "into",
        "about",
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
        "who",
        "can",
        "does",
        "do",
        "using",
        "used",
    }

    def __init__(self, grounding_threshold=0.50):

        if not 0 <= grounding_threshold <= 1:
            raise ValueError(
                "Grounding threshold must be between 0 and 1."
            )

        self.grounding_threshold = grounding_threshold

    def tokenize(self, text):

        words = re.findall(
            r"\b[a-zA-Z][a-zA-Z0-9]+\b",
            text.lower()
        )

        return {
            word
            for word in words
            if word not in self.STOP_WORDS
        }

    def calculate_grounding_score(self, answer, context):

        if not answer or not answer.strip():
            return 0.0

        if not context or not context.strip():
            return 0.0

        answer_words = self.tokenize(answer)
        context_words = self.tokenize(context)

        if not answer_words:
            return 0.0

        supported_words = answer_words.intersection(
            context_words
        )

        score = len(supported_words) / len(answer_words)

        return round(score, 4)

    def is_grounded(self, answer, context):

        score = self.calculate_grounding_score(
            answer=answer,
            context=context
        )

        return score >= self.grounding_threshold

    def evaluate(self, answer, context):

        score = self.calculate_grounding_score(
            answer=answer,
            context=context
        )

        return {
            "grounding_score": score,
            "grounded": score >= self.grounding_threshold,
            "threshold": self.grounding_threshold
        }