import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai


# Locate .env from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)


class GeminiClient:

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                f"GEMINI_API_KEY not found. Checked: {ENV_FILE}"
            )

        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-3.5-flash-lite"

    def generate(self, query):

        response = self.client.interactions.create(
            model=self.model,
            input=query
        )

        return {
            "answer": response.output_text,
            "input_tokens": response.usage.total_input_tokens,
            "output_tokens": response.usage.total_output_tokens,
            "total_tokens": response.usage.total_tokens
        }