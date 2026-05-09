from sentence_transformers import SentenceTransformer
import numpy as np
from config import EMBED_MODEL
_model = None
def get_model():
    global _model
    if _model is None: _model = SentenceTransformer(EMBED_MODEL)
    return _model
def embed(text): return get_model().encode(text).tolist()
def embed_np(text): return get_model().encode(text).astype(np.float32)
def embed_batch(texts): return get_model().encode(texts).astype(np.float32)
