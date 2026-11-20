from app.rag.retrieval import Retriever


def test_build_index():

    retriever = Retriever(
        chunk_size=10,
        overlap=2
    )

    chunks, embeddings = retriever.build_index()

    assert len(chunks) > 0
    assert len(embeddings) == len(chunks)

    print("Number of chunks:", len(chunks))
    print("Embedding shape:", embeddings[0].shape)


def test_search():

    retriever = Retriever(
        chunk_size=10,
        overlap=2
    )

    retriever.build_index()

    results = retriever.search(
        "What is machine learning?",
        top_k=3
    )

    assert len(results) == 3

    print("\nSearch results:")

    for result in results:
        print(
            "Similarity:",
            result["similarity"]
        )
        print(
            "Content:",
            result["content"]
        )
        print()