import re


class QualityEvaluator:

    def normalize(self, text):
        text = text.lower()

        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    def contains_concept(self, answer, concept):
        answer = self.normalize(answer)
        concept = self.normalize(concept)

        if concept in answer:
            return True

        concept_words = concept.split()

        if not concept_words:
            return False

        answer_words = set(answer.split())

        return all(
            word in answer_words
            for word in concept_words
        )

    def evaluate(self, answer, expected_concepts):

        if not answer or not answer.strip():
            return {
                "quality_score": 0.0,
                "matched_concepts": [],
                "missing_concepts": expected_concepts
            }

        matched_concepts = []
        missing_concepts = []

        for concept in expected_concepts:

            if self.contains_concept(
                answer,
                concept
            ):
                matched_concepts.append(concept)
            else:
                missing_concepts.append(concept)

        total_concepts = len(expected_concepts)

        if total_concepts == 0:
            score = 0.0
        else:
            score = (
                len(matched_concepts)
                / total_concepts
            )

        return {
            "quality_score": round(score, 4),
            "matched_concepts": matched_concepts,
            "missing_concepts": missing_concepts
        }