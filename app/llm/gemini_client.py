import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)


class GeminiClient:

    def __init__(self, model_name="gemini-3.5-flash-lite"):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                f"GEMINI_API_KEY not found. Checked: {ENV_FILE}"
            )

        self.client = genai.Client(api_key=api_key)
        self.model = model_name

    def generate(self, query):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        response = self.client.interactions.create(
            model=self.model,
            input=query
        )

        return {
            "model": self.model,
            "answer": response.output_text,
            "input_tokens": response.usage.total_input_tokens,
            "output_tokens": response.usage.total_output_tokens,
            "total_tokens": response.usage.total_tokens
        }