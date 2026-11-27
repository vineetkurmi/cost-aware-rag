from app.rag.quality_evaluator import QualityEvaluator


def test_all_concepts_present():
    evaluator = QualityEvaluator()

    result = evaluator.evaluate(
        answer=(
            "Machine learning is a branch of artificial intelligence "
            "that enables computers to learn patterns from data."
        ),
        expected_concepts=[
            "artificial intelligence",
            "learn",
            "data",
            "patterns"
        ]
    )

    assert result["quality_score"] == 1.0
    assert len(result["matched_concepts"]) == 4
    assert result["missing_concepts"] == []


def test_partial_concepts_present():
    evaluator = QualityEvaluator()

    result = evaluator.evaluate(
        answer=(
            "Machine learning enables computers to learn "
            "from data."
        ),
        expected_concepts=[
            "artificial intelligence",
            "learn",
            "data",
            "patterns"
        ]
    )

    assert result["quality_score"] == 0.5
    assert "learn" in result["matched_concepts"]
    assert "data" in result["matched_concepts"]
    assert "artificial intelligence" in result["missing_concepts"]
    assert "patterns" in result["missing_concepts"]


def test_no_concepts_present():
    evaluator = QualityEvaluator()

    result = evaluator.evaluate(
        answer="Biryani is a popular rice dish.",
        expected_concepts=[
            "machine learning",
            "data",
            "patterns"
        ]
    )

    assert result["quality_score"] == 0.0
    assert result["matched_concepts"] == []
    assert len(result["missing_concepts"]) == 3


def test_empty_answer():
    evaluator = QualityEvaluator()

    result = evaluator.evaluate(
        answer="",
        expected_concepts=[
            "machine learning",
            "data"
        ]
    )

    assert result["quality_score"] == 0.0
    assert result["matched_concepts"] == []
    assert result["missing_concepts"] == [
        "machine learning",
        "data"
    ]


def test_multi_word_concept():
    evaluator = QualityEvaluator()

    result = evaluator.evaluate(
        answer=(
            "Supervised learning uses labeled data "
            "to train a model."
        ),
        expected_concepts=[
            "supervised learning",
            "labeled data",
            "train",
            "model"
        ]
    )

    assert result["quality_score"] == 1.0