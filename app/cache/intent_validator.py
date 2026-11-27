import re


class IntentValidator:

    OPPOSITE_GROUPS = [
        {"advantages", "disadvantages"},
        {"pros", "cons"},
        {"benefits", "drawbacks"},
        {"positive", "negative"},
        {"good", "bad"},
        {"increase", "decrease"},
        {"improve", "worsen"},
        {"safe", "unsafe"},
        {"success", "failure"},
        {"allow", "prevent"},
        {"descent", "ascent"},
        {"overfitting", "underfitting"},
        {"encrypt", "decrypt"},
        {"enable", "disable"},
    ]

    DISTINCT_CONCEPT_GROUPS = [
        {"data science", "data engineering"},
    ]

    # Canonical concepts used by the cache compatibility layer.
    CONCEPT_PATTERNS = {
        "machine learning": [
            r"\bmachine learning\b",
        ],
        "deep learning": [
            r"\bdeep learning\b",
        ],
        "supervised learning": [
            r"\bsupervised learning\b",
            r"\bsupervised\b(?=.*\bunsupervised\b)",
        ],
        "unsupervised learning": [
            r"\bunsupervised learning\b",
            r"\bunsupervised\b(?=.*\bsupervised\b)",
        ],
        "neural network": [
            r"\bneural network\b",
            r"\bneural networks\b",
        ],
        "data science": [
            r"\bdata science\b",
        ],
        "data engineering": [
            r"\bdata engineering\b",
        ],
    }

    COMPARISON_PATTERNS = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifference\b",
        r"\bdifferences\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\badvantages and disadvantages\b",
        r"\bpros and cons\b",
        r"\btrade[- ]offs?\b",
    ]

    ANALYSIS_PATTERNS = [
        r"\banalyze\b",
        r"\banalysis\b",
        r"\bevaluate\b",
        r"\bderive\b",
        r"\bprove\b",
    ]

    RELATIONSHIP_PATTERNS = [
        r"\brelated to\b",
        r"\brelated\b",
        r"\brelationship between\b",
        r"\bconnected to\b",
        r"\bconnection between\b",
        r"\blink between\b",
        r"\bhow are .* related\b",
        r"\bhow is .* related\b",
    ]

    ADVANTAGE_PATTERNS = [
        r"\badvantages?\b",
        r"\bbenefits?\b",
        r"\bpros\b",
        r"\bstrengths?\b",
    ]

    DISADVANTAGE_PATTERNS = [
        r"\bdisadvantages?\b",
        r"\bdrawbacks?\b",
        r"\bcons\b",
        r"\bweaknesses?\b",
        r"\blimitations?\b",
    ]

    PURPOSE_PATTERNS = [
        r"\bwhat is .* used for\b",
        r"\bwhat are .* used for\b",
        r"\bwhat is the purpose of\b",
        r"\bwhat are the purposes of\b",
        r"\bpurpose of\b",
        r"\bused for\b",
        r"\buse of\b",
        r"\buses of\b",
    ]

    REASON_PATTERNS = [
        r"\bwhy\b",
        r"\bwhy is\b",
        r"\bwhy are\b",
        r"\bwhy does\b",
        r"\bwhy do\b",
        r"\bwhy can\b",
    ]

    EXAMPLE_PATTERNS = [
        r"\bexample\b",
        r"\bexamples\b",
        r"\bfor example\b",
        r"\btypes of\b",
        r"\bkinds of\b",
        r"\bkind of\b",
    ]

    COMPONENT_PATTERNS = [
        r"\bcomponents?\b",
        r"\bparts?\b",
        r"\belements?\b",
        r"\bfeatures?\b",
        r"\blabels?\b",
        r"\bsteps?\b",
        r"\bstages?\b",
    ]

    def normalize(self, text):
        return set(
            re.findall(
                r"\b[a-z]+\b",
                text.lower()
            )
        )

    def contains_phrase(self, text, phrase):
        return bool(
            re.search(
                r"\b" + re.escape(phrase) + r"\b",
                text.lower()
            )
        )

    def extract_concepts(self, text):
        """
        Extract canonical concepts from a query.

        Handles:
        - singular/plural forms
        - coordinated concepts such as
          "supervised and unsupervised learning"
        """

        text = text.lower()

        concepts = set()

        for concept, patterns in self.CONCEPT_PATTERNS.items():

            for pattern in patterns:

                if re.search(pattern, text):
                    concepts.add(concept)
                    break

        return concepts

    def are_concepts_compatible(self, query1, query2):
        """
        Check whether two queries refer to compatible concepts.

        Exact concept matching is used by default.

        Reason questions are allowed to be more specific as long
        as they share at least one recognized core concept.
        """

        concepts1 = self.extract_concepts(query1)
        concepts2 = self.extract_concepts(query2)

        if not concepts1 or not concepts2:
            return True

        answer_intent1 = self.get_answer_intent(query1)
        answer_intent2 = self.get_answer_intent(query2)

        # Reason questions can be progressively more specific.

        # Example:
        # "Why is deep learning useful?"
        # "Why are neural networks useful for deep learning?"

        # Both share "deep learning", so they can safely be
        # considered compatible.
        if (
            answer_intent1 == "reason"
            and answer_intent2 == "reason"
        ):
            return bool(
                concepts1.intersection(concepts2)
            )

        # For other intents, keep the stricter exact concept
        # matching rule.
        return concepts1 == concepts2

    def has_comparison_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.COMPARISON_PATTERNS
        )

    def has_analysis_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.ANALYSIS_PATTERNS
        )

    def has_relationship_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.RELATIONSHIP_PATTERNS
        )

    def has_advantage_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.ADVANTAGE_PATTERNS
        )

    def has_disadvantage_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.DISADVANTAGE_PATTERNS
        )

    def has_purpose_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.PURPOSE_PATTERNS
        )

    def has_reason_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.REASON_PATTERNS
        )

    def has_example_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.EXAMPLE_PATTERNS
        )

    def has_component_intent(self, text):
        text = text.lower()

        return any(
            re.search(pattern, text)
            for pattern in self.COMPONENT_PATTERNS
        )

    def has_multi_concept_intent(self, text):
        text = text.lower()

        if self.has_comparison_intent(text):
            return True

        if self.has_relationship_intent(text):
            return True

        if (
            " and " in text
            and (
                "what is the difference" in text
                or "how are" in text
                or "how is" in text
            )
        ):
            return True

        return False

    def get_answer_intent(self, text):
        """
        Classify the type of answer the user is requesting.

        More specific intents are checked first so that
        semantically related questions do not incorrectly
        share cached answers.
        """

        text = text.lower()

        # Advantages + disadvantages together represent
        # a trade-off/comparison-style question.
        if (
            self.has_advantage_intent(text)
            and self.has_disadvantage_intent(text)
        ):
            return "comparison"

        if self.has_comparison_intent(text):
            return "comparison"

        if self.has_analysis_intent(text):
            return "analysis"

        if self.has_relationship_intent(text):
            return "relationship"

        if self.has_advantage_intent(text):
            return "advantages"

        if self.has_disadvantage_intent(text):
            return "disadvantages"

        if self.has_purpose_intent(text):
            return "purpose"

        if self.has_reason_intent(text):
            return "reason"

        if self.has_example_intent(text):
            return "examples"

        if self.has_component_intent(text):
            return "components"

        return "general"

    def is_compatible(self, query1, query2):

        words1 = self.normalize(query1)
        words2 = self.normalize(query2)

        answer_intent1 = self.get_answer_intent(query1)
        answer_intent2 = self.get_answer_intent(query2)

        # Different answer types should never share a cached answer.
        if answer_intent1 != answer_intent2:
            return False

        # Same answer type is not enough.
        # The underlying concepts/topics must also match.
        if not self.are_concepts_compatible(
            query1,
            query2
        ):
            return False

        comparison1 = self.has_comparison_intent(query1)
        comparison2 = self.has_comparison_intent(query2)

        if comparison1 != comparison2:
            return False

        analysis1 = self.has_analysis_intent(query1)
        analysis2 = self.has_analysis_intent(query2)

        if analysis1 != analysis2:
            return False

        relationship1 = self.has_relationship_intent(query1)
        relationship2 = self.has_relationship_intent(query2)

        if relationship1 != relationship2:
            return False

        multi_concept1 = self.has_multi_concept_intent(query1)
        multi_concept2 = self.has_multi_concept_intent(query2)

        if multi_concept1 != multi_concept2:
            return False

        # Prevent opposite meanings from sharing cached answers.
        for group in self.OPPOSITE_GROUPS:

            terms1 = words1.intersection(group)
            terms2 = words2.intersection(group)

            if (
                terms1
                and terms2
                and terms1 != terms2
            ):
                return False

        # Prevent explicitly distinct concepts from sharing answers.
        for group in self.DISTINCT_CONCEPT_GROUPS:

            for concept1 in group:
                for concept2 in group:

                    if concept1 == concept2:
                        continue

                    if (
                        self.contains_phrase(
                            query1,
                            concept1
                        )
                        and self.contains_phrase(
                            query2,
                            concept2
                        )
                    ):
                        return False

        return True