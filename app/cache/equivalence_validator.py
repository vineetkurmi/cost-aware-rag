import re


class EquivalenceValidator:

    STOP_WORDS = {
        "a",
        "an",
        "the",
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
        "please",
        "could",
        "would",
        "you",
        "me",
        "tell",
        "give",
        "simple",
        "simply",
        "terms",
        "term",
        "words",
        "word",
        "language",
    }

    CONCEPT_PATTERNS = {
        "machine learning": [
            r"\bmachine learning\b",
        ],
        "deep learning": [
            r"\bdeep learning\b",
        ],
        "supervised learning": [
            r"\bsupervised learning\b",
        ],
        "unsupervised learning": [
            r"\bunsupervised learning\b",
        ],
        "neural network": [
            r"\bneural network\b",
            r"\bneural networks\b",
        ],
        "artificial intelligence": [
            r"\bartificial intelligence\b",
            r"\bai\b",
        ],
        "data science": [
            r"\bdata science\b",
        ],
        "data engineering": [
            r"\bdata engineering\b",
        ],
    }

    def normalize(self, text):
        text = text.lower().strip()

        text = re.sub(
            r"[^\w\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text

    def extract_concepts(self, text):
        text = self.normalize(text)

        concepts = set()

        for concept, patterns in self.CONCEPT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text):
                    concepts.add(concept)
                    break

        return concepts

    def is_definition_question(self, text):
        text = self.normalize(text)

        patterns = [
            r"\bwhat is\b",
            r"\bdefine\b",
            r"\bwhat does .* mean\b",
            r"\bmeaning of\b",
            r"\bexplain\b",
            r"\bdescribe\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in patterns
        )

    def is_how_question(self, text):
        text = self.normalize(text)

        patterns = [
            r"\bhow does\b",
            r"\bhow do\b",
            r"\bhow can\b",
            r"\bhow is\b",
            r"\bhow are\b",
            r"\bexplain how\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in patterns
        )

    def is_advantages_question(self, text):
        text = self.normalize(text)

        patterns = [
            r"\badvantages?\b",
            r"\bbenefits?\b",
            r"\bpros\b",
            r"\bstrengths?\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in patterns
        )

    def is_disadvantages_question(self, text):
        text = self.normalize(text)

        patterns = [
            r"\bdisadvantages?\b",
            r"\bdrawbacks?\b",
            r"\bcons\b",
            r"\bweaknesses?\b",
            r"\blimitations?\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in patterns
        )

    def is_comparison_question(self, text):
        text = self.normalize(text)

        patterns = [
            r"\bcompare\b",
            r"\bcomparison\b",
            r"\bdifference\b",
            r"\bdifferences\b",
            r"\bversus\b",
            r"\bvs\b",
            r"\btrade[- ]offs?\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in patterns
        )

    def is_relationship_question(self, text):
        text = self.normalize(text)

        patterns = [
            r"\brelated\b",
            r"\brelationship\b",
            r"\bconnected\b",
            r"\bconnection\b",
            r"\blink\b",
        ]

        return any(
            re.search(pattern, text)
            for pattern in patterns
        )

    def is_reason_question(self, text):
        text = self.normalize(text)

        return bool(
            re.search(
                r"\bwhy\b",
                text
            )
        )

    def get_intent(self, text):
        """
        Return the most specific requested information type.
        """

        if (
            self.is_advantages_question(text)
            and self.is_disadvantages_question(text)
        ):
            return "pros_and_cons"

        if self.is_advantages_question(text):
            return "advantages"

        if self.is_disadvantages_question(text):
            return "disadvantages"

        if self.is_comparison_question(text):
            return "comparison"

        if self.is_relationship_question(text):
            return "relationship"

        if self.is_reason_question(text):
            return "reason"

        if self.is_how_question(text):
            return "how"

        if self.is_definition_question(text):
            return "definition"

        return "general"

    def extract_content_words(self, text):
        text = self.normalize(text)

        words = text.split()

        return {
            word
            for word in words
            if word not in self.STOP_WORDS
        }

    def calculate_word_overlap(self, query1, query2):
        words1 = self.extract_content_words(query1)
        words2 = self.extract_content_words(query2)

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        return len(intersection) / len(union)

    def are_equivalent(
        self,
        query1,
        query2,
        similarity
    ):
        """
        Conservative semantic equivalence check.

        A cache HIT requires:
        1. Same core concept
        2. Same broad requested information type
        3. Sufficient semantic similarity
        4. Additional lexical agreement for comparison questions

        Similarity alone is never sufficient.
        """

        normalized1 = self.normalize(query1)
        normalized2 = self.normalize(query2)

        if normalized1 == normalized2:
            return True

        concepts1 = self.extract_concepts(query1)
        concepts2 = self.extract_concepts(query2)

        if concepts1 != concepts2:
            return False

        advantages1 = self.is_advantages_question(query1)
        advantages2 = self.is_advantages_question(query2)

        disadvantages1 = self.is_disadvantages_question(query1)
        disadvantages2 = self.is_disadvantages_question(query2)

        if advantages1 and disadvantages2:
            return False

        if disadvantages1 and advantages2:
            return False

        intent1 = self.get_intent(query1)
        intent2 = self.get_intent(query2)

        if intent1 != intent2:
            return False

        overlap = self.calculate_word_overlap(
            query1,
            query2
        )

        if intent1 == "comparison":

            if concepts1 != concepts2:
                return False

            if (
                similarity >= 0.90
                and overlap >= 0.40
            ):
                return True

            return False

        if intent1 == "relationship":

            if concepts1 != concepts2:
                return False

        if (
            similarity >= 0.80
            and overlap >= 0.30
        ):
            return True

        if (
            similarity >= 0.90
            and overlap >= 0.20
        ):
            return True

        return False