from app.cache.equivalence_validator import EquivalenceValidator


def test_exact_question_is_equivalent():
    validator = EquivalenceValidator()

    assert validator.are_equivalent(
        "What is machine learning?",
        "What is machine learning?",
        1.0
    )


def test_clear_definition_paraphrase_is_equivalent():
    validator = EquivalenceValidator()

    assert validator.are_equivalent(
        "What is machine learning?",
        "Explain machine learning in simple terms.",
        0.85
    )


def test_clear_definition_rephrasing_is_equivalent():
    validator = EquivalenceValidator()

    assert validator.are_equivalent(
        "Define machine learning.",
        "What does machine learning mean?",
        0.85
    )


def test_same_topic_different_intent_is_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is machine learning?",
        "What are the advantages of machine learning?",
        0.95
    )


def test_advantages_and_disadvantages_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What are the advantages of machine learning?",
        "What are the disadvantages of machine learning?",
        0.95
    )


def test_definition_and_how_question_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is supervised learning?",
        "How does supervised learning work?",
        0.90
    )


def test_different_concepts_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is machine learning?",
        "What is deep learning?",
        0.95
    )


def test_different_comparison_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "Compare machine learning and deep learning.",
        "Compare supervised learning and unsupervised learning.",
        0.95
    )


def test_comparison_and_definition_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "Compare machine learning and deep learning.",
        "What is machine learning?",
        0.95
    )


def test_related_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "How are neural networks related to deep learning?",
        "What is deep learning?",
        0.90
    )


def test_unrelated_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What is machine learning?",
        "How do I cook biryani?",
        0.10
    )


def test_opposite_questions_are_not_equivalent():
    validator = EquivalenceValidator()

    assert not validator.are_equivalent(
        "What are the advantages of supervised learning?",
        "What are the disadvantages of supervised learning?",
        0.90
    )