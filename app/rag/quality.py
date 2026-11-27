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

    META_PHRASES = {
        "based on the provided context",
        "according to the provided context",
        "the provided context",
        "the provided text",
        "the context does not",
        "the context does not explicitly",
        "does not explicitly list",
        "could not find",
        "not mentioned in the provided context",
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

    def split_sentences(self, text):

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def remove_meta_phrases(self, sentence):

        cleaned_sentence = sentence

        for phrase in self.META_PHRASES:
            cleaned_sentence = re.sub(
                re.escape(phrase),
                "",
                cleaned_sentence,
                flags=re.IGNORECASE
            )

        return cleaned_sentence.strip()

    def is_meta_sentence(self, sentence):

        sentence_lower = sentence.lower().strip()

        meta_patterns = [
            "note:",
            "the provided text cuts off",
            "the provided text is incomplete",
            "the provided context is incomplete",
            "the provided context does not list",
            "does not explicitly list",
            "does not explicitly mention",
            "could not find",
            "not mentioned in the provided context",
            "the context does not contain",
            "the context does not provide",
        ]

        return any(
            pattern in sentence_lower
            for pattern in meta_patterns
        )

    def sentence_grounding_score(
        self,
        sentence,
        context_words
    ):

        sentence_words = self.tokenize(sentence)

        if not sentence_words:
            return 0.0

        supported_words = sentence_words.intersection(
            context_words
        )

        return (
            len(supported_words)
            / len(sentence_words)
        )

    def calculate_grounding_score(
        self,
        answer,
        context
    ):

        if not answer or not answer.strip():
            return 0.0

        if not context or not context.strip():
            return 0.0

        context_words = self.tokenize(context)

        if not context_words:
            return 0.0

        sentences = self.split_sentences(answer)

        content_scores = []

        for sentence in sentences:

            if self.is_meta_sentence(sentence):
                continue

            cleaned_sentence = self.remove_meta_phrases(
                sentence
            )

            if not cleaned_sentence:
                continue

            score = self.sentence_grounding_score(
                cleaned_sentence,
                context_words
            )

            content_scores.append(score)

        if not content_scores:
            return 0.0

        score = (
            sum(content_scores)
            / len(content_scores)
        )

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