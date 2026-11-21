from app.llm.gemini_client import GeminiClient


class LargeModel:

    def __init__(
        self,
        model_name="gemini-3.5-flash-lite",
        client=None
    ):

        self.model_name = model_name

        self.client = (
            client
            if client is not None
            else GeminiClient(model_name=model_name)
        )

    def generate(self, query):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        response = self.client.generate(query)

        return {
            "model": self.model_name,
            "answer": response["answer"],
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"],
        }