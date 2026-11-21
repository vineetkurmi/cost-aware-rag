from app.llm.small_model import SmallModel
from app.llm.large_model import LargeModel


class FakeClient:

    def generate(self, query):

        return {
            "model": "fake-model",
            "answer": f"Fake response for: {query}",
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30
        }


def test_small_model():

    model = SmallModel(
        model_name="fake-small-model",
        client=FakeClient()
    )

    result = model.generate("What is machine learning?")

    assert result["model"] == "fake-small-model"
    assert result["answer"] == "Fake response for: What is machine learning?"
    assert result["input_tokens"] == 10
    assert result["output_tokens"] == 20
    assert result["total_tokens"] == 30


def test_large_model():

    model = LargeModel(
        model_name="fake-large-model",
        client=FakeClient()
    )

    result = model.generate(
        "Analyze the advantages and disadvantages of machine learning."
    )

    assert result["model"] == "fake-large-model"
    assert result["answer"].startswith("Fake response")
    assert result["input_tokens"] == 10
    assert result["output_tokens"] == 20
    assert result["total_tokens"] == 30


def test_small_model_rejects_empty_query():

    model = SmallModel(
        model_name="fake-small-model",
        client=FakeClient()
    )

    try:
        model.generate("")
        assert False
    except ValueError as e:
        assert str(e) == "Query cannot be empty."


def test_large_model_rejects_empty_query():

    model = LargeModel(
        model_name="fake-large-model",
        client=FakeClient()
    )

    try:
        model.generate("   ")
        assert False
    except ValueError as e:
        assert str(e) == "Query cannot be empty."