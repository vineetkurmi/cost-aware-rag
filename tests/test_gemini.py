
from app.llm.gemini_client import GeminiClient

gemini = GeminiClient()

response = gemini.client.interactions.create(
    model=gemini.model,
    input="Explain machine learning in two sentences."
)

print("\n--- Gemini Response ---")
print(response.output_text)

print("\n--- Usage Metadata ---")
print(response.usage)

print("\n--- Token Counts ---")
print("Input tokens:", response.usage.total_input_tokens)
print("Output tokens:", response.usage.total_output_tokens)
print("Total tokens:", response.usage.total_tokens)
