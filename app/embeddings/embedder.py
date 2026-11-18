from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, text):
        return self.model.encode(text)

    def similarity(self, vector1, vector2):
        score = np.dot(vector1, vector2) / (
            np.linalg.norm(vector1) *
            np.linalg.norm(vector2)
        )

        return float(score)