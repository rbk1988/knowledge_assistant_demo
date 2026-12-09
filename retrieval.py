"""In-memory retriever that reuses your chunking strategies and cached embedders."""
import numpy as np
from embedders import make_embedder
from strategies import STRATEGIES


class Retriever:
    def __init__(self, docs, chunking, embedding, include_breadcrumb=True):
        fn = STRATEGIES[chunking["strategy"]]
        self.chunks = []
        for pid, rel, raw in docs:
            for c in fn(raw, rel, chunking):
                self.chunks.append(dict(c, page=pid))
        self.emb = make_embedder(embedding)
        texts = [f"{c['breadcrumb']}\n\n{c['text']}" if include_breadcrumb else c["text"] for c in self.chunks]
        self.vecs = self.emb.embed(texts, "document")

    def search(self, question, k=5):
        q = self.emb.embed([question], "query")[0]
        sims = self.vecs @ q
        order = np.argsort(-sims)[:k]
        return [dict(self.chunks[j], score=float(sims[j]), chunk_index=int(j)) for j in order]
