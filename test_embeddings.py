from app.embeddings.embedder import Embedder

embedder = Embedder()

query1 = "What is machine learning?"
query2 = "Explain machine learning"
query3 = "How to cook biryani?"

vector1 = embedder.encode(query1)
vector2 = embedder.encode(query2)
vector3 = embedder.encode(query3)

score1 = embedder.similarity(vector1, vector2)
score2 = embedder.similarity(vector1, vector3)

print("Similarity between similar queries:", score1)
print("Similarity between different queries:", score2)