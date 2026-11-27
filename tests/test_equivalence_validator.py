from app.cache.equivalence_validator import EquivalenceValidator


def test_exact_match_is_equivalent():
    validator = EquivalenceValidator()

    assert validator.are_equivalent(
        "What is machine learning?",
        "What is machine learning?",
        1.0
    )


def test_clear_paraphrase_is_equivalent():
    validator = EquivalenceValidator()

    assert validator.are_equivalent(
        "What is machine learning?",
        "Please explain machine learning.",
        0.90
    )


def test_unrelated_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is machine learning?",
        "How do I cook biryani?",
        0.10
    )


def test_different_comparison_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is the difference between supervised and unsupervised learning?",
        "What is the difference between machine learning and deep learning?",
        0.95
    )


def test_related_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "How are neural networks related to deep learning?",
        "What is deep learning?",
        0.90
    )


def test_same_topic_different_question_is_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is machine learning?",
        "What are the advantages of machine learning?",
        0.90
    )