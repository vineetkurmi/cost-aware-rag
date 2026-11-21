from app.rag.quality import QualityController


def test_supported_answer_is_grounded():

    controller = QualityController(
        grounding_threshold=0.50
    )

    context = """
    Machine learning enables computers to learn
    patterns from data without being explicitly programmed.
    """

    answer = """
    Machine learning enables computers to learn
    patterns from data.
    """

    result = controller.evaluate(
        answer=answer,
        context=context
    )

    assert result["grounded"] is True
    assert result["grounding_score"] >= 0.50


def test_unsupported_answer_is_not_grounded():

    controller = QualityController(
        grounding_threshold=0.50
    )

    context = """
    Machine learning enables computers to learn
    patterns from data.
    """

    answer = """
    Machine learning was invented by Arthur Samuel
    in 1959.
    """

    result = controller.evaluate(
        answer=answer,
        context=context
    )

    assert result["grounded"] is False
    assert result["grounding_score"] < 0.50


def test_empty_answer_is_not_grounded():

    controller = QualityController()

    result = controller.evaluate(
        answer="",
        context="Machine learning is a branch of AI."
    )

    assert result["grounded"] is False
    assert result["grounding_score"] == 0.0


def test_empty_context_is_not_grounded():

    controller = QualityController()

    result = controller.evaluate(
        answer="Machine learning learns patterns.",
        context=""
    )

    assert result["grounded"] is False
    assert result["grounding_score"] == 0.0


def test_invalid_threshold_raises_error():

    try:
        QualityController(
            grounding_threshold=1.5
        )
        assert False
    except ValueError:
        assert True