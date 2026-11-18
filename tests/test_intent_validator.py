
from app.cache.intent_validator import IntentValidator

validator = IntentValidator()

test_cases = [
    (
        "What are the advantages of Python?",
        "What are the disadvantages of Python?",
        False
    ),
    (
        "What are the advantages of Python?",
        "Explain the advantages of Python",
        True
    ),
    (
        "What are the benefits of machine learning?",
        "What are the drawbacks of machine learning?",
        False
    ),
    (
        "Explain machine learning",
        "What is machine learning?",
        True
    ),
]

for query1, query2, expected in test_cases:

    result = validator.is_compatible(query1, query2)

    print(f"\nQuery 1: {query1}")
    print(f"Query 2: {query2}")
    print(f"Compatible: {result}")
    print(f"Expected: {expected}")
    print(f"Test passed: {result == expected}")
