from app.rag.generation import RAGGenerator


def test_rag_generation():

    rag = RAGGenerator(
        chunk_size=10,
        overlap=2,
        similarity_threshold=0.5,
        top_k=3
    )

    result = rag.generate(
        "What is machine learning?"
    )

    assert "answer" in result
    assert result["answer"]

    assert "sources" in result
    assert len(result["sources"]) > 0

    assert "input_tokens" in result
    assert "output_tokens" in result
    assert "total_tokens" in result

    print("\nRAG Answer:")
    print(result["answer"])

    print("\nSources:")

    for source in result["sources"]:
        print(
            "Similarity:",
            source["similarity"]
        )
        print(
            "Content:",
            source["content"]
        )

    print("\nToken Usage:")
    print("Input:", result["input_tokens"])
    print("Output:", result["output_tokens"])
    print("Total:", result["total_tokens"])