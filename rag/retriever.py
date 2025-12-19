import faiss
import pickle
from sentence_transformers import SentenceTransformer

INDEX_PATH = "rag/faiss.index"
META_PATH = "rag/metadata.pkl"

class Retriever:
    def __init__(self):
        self.index = faiss.read_index(INDEX_PATH)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        with open(META_PATH, "rb") as f:
            self.texts = pickle.load(f)

    def retrieve(self, query, top_k=2):
        query_emb = self.embedder.encode([query])
        distances, indices = self.index.search(query_emb, top_k)

        return [self.texts[i] for i in indices[0]]
