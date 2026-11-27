from app.cache.intent_validator import IntentValidator


def test_simple_paraphrases_are_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What is machine learning?",
        "Explain machine learning."
    )


def test_supervised_learning_paraphrases_are_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What is supervised learning?",
        "Explain supervised learning."
    )


def test_unsupervised_learning_paraphrases_are_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What is unsupervised learning?",
        "Explain unsupervised learning."
    )


def test_comparison_is_not_compatible_with_simple_question():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is machine learning?",
        "Compare machine learning and deep learning."
    )


def test_analysis_is_not_compatible_with_simple_question():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is machine learning?",
        "Analyze machine learning."
    )


def test_related_neural_network_question_is_not_compatible():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is a neural network?",
        "How are neural networks related to deep learning?"
    )


def test_opposite_intents_are_incompatible():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What are the advantages of machine learning?",
        "What are the disadvantages of machine learning?"
    )


def test_distinct_concepts_are_incompatible():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is data science?",
        "What is data engineering?"
    )


def test_same_analysis_intent_can_be_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "Analyze machine learning.",
        "Evaluate machine learning."
    )


def test_definition_is_not_compatible_with_advantages():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is machine learning?",
        "What are the advantages of machine learning?"
    )


def test_definition_is_not_compatible_with_disadvantages():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is supervised learning?",
        "What are the disadvantages of supervised learning?"
    )


def test_advantages_are_not_compatible_with_disadvantages():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What are the advantages of deep learning?",
        "What are the disadvantages of deep learning?"
    )


def test_definition_is_not_compatible_with_comparison():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is machine learning?",
        "Compare machine learning and deep learning."
    )


def test_same_advantages_intent_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What are the advantages of machine learning?",
        "What are the benefits of machine learning?"
    )


def test_same_disadvantages_intent_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What are the disadvantages of machine learning?",
        "What are the limitations of machine learning?"
    )


def test_definition_is_not_compatible_with_purpose():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is supervised learning?",
        "What is supervised learning used for?"
    )


def test_definition_is_not_compatible_with_reason():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is deep learning?",
        "Why are neural networks useful for deep learning?"
    )


def test_definition_is_not_compatible_with_examples():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is machine learning?",
        "What are examples of machine learning?"
    )


def test_definition_is_not_compatible_with_components():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What is supervised learning?",
        "What are labels used for in supervised learning?"
    )


def test_same_purpose_intent_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What is machine learning used for?",
        "What are the uses of machine learning?"
    )


def test_same_reason_intent_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "Why is deep learning useful?",
        "Why are neural networks useful for deep learning?"
    )


def test_same_examples_intent_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What are examples of machine learning?",
        "What kinds of machine learning are there?"
    )


def test_same_components_intent_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "What are the components of supervised learning?",
        "What are the parts of supervised learning?"
    )

def test_different_comparison_pairs_are_incompatible():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "Compare supervised learning and unsupervised learning.",
        "Compare machine learning and deep learning."
    )


def test_same_comparison_pair_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "Compare supervised learning and unsupervised learning.",
        "What is the difference between supervised and unsupervised learning?"
    )


def test_supervised_advantages_are_not_compatible_with_machine_learning_advantages():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What are the advantages of supervised learning?",
        "What are the advantages of machine learning?"
    )


def test_different_relationships_are_incompatible():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "How are neural networks related to machine learning?",
        "How are neural networks related to deep learning?"
    )


def test_same_relationship_is_compatible():
    validator = IntentValidator()

    assert validator.is_compatible(
        "How are neural networks related to deep learning?",
        "What is the relationship between neural networks and deep learning?"
    )


def test_neural_network_advantages_are_not_compatible_with_deep_learning_advantages():
    validator = IntentValidator()

    assert not validator.is_compatible(
        "What are the advantages of neural networks?",
        "What are the advantages of deep learning?"
    )