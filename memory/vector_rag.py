import chromadb
from utils.embedder import embed
from config import CHROMA_DIR, TOP_K

class VectorMemory:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.col = self.client.get_or_create_collection(
            "uma_memory", metadata={"hnsw:space":"cosine"})

    def add(self, text, meta):
        if not text.strip(): return
        self.col.add(documents=[text], embeddings=[embed(text)],
                     metadatas=[meta], ids=[meta["id"]])

    def search(self, query, top_k=TOP_K):
        if self.col.count() == 0: return []
        r = self.col.query(query_embeddings=[embed(query)],
                           n_results=min(top_k, self.col.count()))
        return r["documents"][0] if r["documents"] else []

    def count(self): return self.col.count()
