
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

    # Related but distinct technical concepts
    DISTINCT_CONCEPT_GROUPS = [
        {"data science", "data engineering"},
    ]

    def normalize(self, text):
        return set(re.findall(r"\b[a-z]+\b", text.lower()))

    def contains_phrase(self, text, phrase):
        return bool(
            re.search(
                r"\b" + re.escape(phrase) + r"\b",
                text.lower()
            )
        )

    def is_compatible(self, query1, query2):

        words1 = self.normalize(query1)
        words2 = self.normalize(query2)

        # Check opposing words
        for group in self.OPPOSITE_GROUPS:

            terms1 = words1.intersection(group)
            terms2 = words2.intersection(group)

            if terms1 and terms2 and terms1 != terms2:
                return False

        # Check distinct multi-word technical concepts
        for group in self.DISTINCT_CONCEPT_GROUPS:

            for concept1 in group:
                for concept2 in group:

                    if concept1 == concept2:
                        continue

                    if (
                        self.contains_phrase(query1, concept1)
                        and self.contains_phrase(query2, concept2)
                    ):
                        return False

        return True
