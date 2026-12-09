"""Embedding providers behind one interface, with an on-disk cache so re-running an
experiment (or another experiment that reuses the same chunk text) costs nothing.

Add a provider: write a class with `_call(texts, input_type) -> list[list[float]]`
and register it in PROVIDERS.
"""
import hashlib, os, re, sqlite3, time, zlib
from pathlib import Path
import numpy as np
from chunker import count_tokens

CACHE_PATH = Path(os.getenv("EMBED_CACHE", ".cache/embeddings.sqlite"))


class _Cache:
    def __init__(self):
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(CACHE_PATH)
        self.db.execute("create table if not exists e (k text primary key, v blob)")

    def get(self, k):
        r = self.db.execute("select v from e where k=?", (k,)).fetchone()
        return np.frombuffer(r[0], dtype=np.float32) if r else None

    def put_many(self, items):
        self.db.executemany("insert or replace into e values (?,?)",
                            [(k, v.astype(np.float32).tobytes()) for k, v in items])
        self.db.commit()


class Embedder:
    def __init__(self, provider, model="none", dim=512, batch_tokens=8000, max_batch=64, min_interval=0.0, **_):
        self.provider, self.model, self.dim = provider, model, int(dim)
        self.batch_tokens, self.max_batch, self.min_interval = batch_tokens, max_batch, min_interval
        self.cache = _Cache()
        self.api_texts = 0          # texts actually sent to the provider (cost tracking)
        self.api_tokens = 0
        self._last = 0.0

    def _key(self, text, input_type):
        return hashlib.sha256(f"{self.provider}|{self.model}|{self.dim}|{input_type}|{text}".encode()).hexdigest()

    def embed(self, texts, input_type):
        """Returns an (n, dim) float32 array of L2-normalised vectors."""
        keys = [self._key(t, input_type) for t in texts]
        found = {k: self.cache.get(k) for k in set(keys)}
        missing = [(k, t) for k, t in dict(zip(keys, texts)).items() if found[k] is None]
        for batch in self._batches(missing):
            vecs = self._with_retry([t for _, t in batch], input_type)
            new = []
            for (k, _), v in zip(batch, vecs):
                v = np.asarray(v, dtype=np.float32); v = v / (np.linalg.norm(v) or 1.0)
                found[k] = v; new.append((k, v))
            self.cache.put_many(new)
            self.api_texts += len(batch); self.api_tokens += sum(count_tokens(t) for _, t in batch)
        return np.vstack([found[k] for k in keys])

    def _batches(self, items):
        batch, tok = [], 0
        for it in items:
            t = count_tokens(it[1])
            if batch and (tok + t > self.batch_tokens or len(batch) >= self.max_batch):
                yield batch; batch, tok = [], 0
            batch.append(it); tok += t
        if batch: yield batch

    def _with_retry(self, texts, input_type, tries=6):
        for a in range(tries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0: time.sleep(wait)
            try:
                out = self._call(texts, input_type); self._last = time.time(); return out
            except Exception as e:  # rate limits etc.
                if a == tries - 1: raise
                delay = min(60, 5 * 2 ** a); print(f"   embed retry in {delay}s: {str(e)[:100]}")
                time.sleep(delay)


class Voyage(Embedder):
    def __init__(self, **kw):
        super().__init__(**kw)
        import voyageai
        self.client = voyageai.Client()                       # VOYAGE_API_KEY
    def _call(self, texts, input_type):
        return self.client.embed(texts, model=self.model, input_type=input_type,
                                 output_dimension=self.dim).embeddings


class OpenAI(Embedder):
    def __init__(self, **kw):
        super().__init__(**kw)
        from openai import OpenAI as C
        self.client = C()                                     # OPENAI_API_KEY
    def _call(self, texts, input_type):                       # no query/document distinction
        r = self.client.embeddings.create(model=self.model, input=texts, dimensions=self.dim)
        return [d.embedding for d in r.data]


class Hashing(Embedder):
    """Free, offline lexical baseline (hashed bag-of-words). Not semantic: use it to test the
    harness and as a floor that any real embedding model should beat."""
    def _call(self, texts, input_type):
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = zlib.crc32(w.encode())
                v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            out.append(v)
        return out


PROVIDERS = {"voyage": Voyage, "openai": OpenAI, "hashing": Hashing}


def make_embedder(cfg: dict) -> Embedder:
    cfg = dict(cfg); return PROVIDERS[cfg["provider"]](**cfg)
