"""Search backend that prefers Supabase (pgvector) and falls back to the in-memory index.

Why: a free Supabase project pauses after a period of inactivity, and the app must keep working then.
  - A quick probe checks whether Supabase answers; any error, timeout or empty reply counts as "down".
  - While down, queries use the in-memory index (built lazily, only when first needed) and Supabase is not retried for
    `cooldown` seconds, so users do not wait for a timeout on every question.
  - Both paths use the same query embedding (voyage), so only the nearest-neighbour search differs.
Search results have the same shape as Retriever.search: dicts with breadcrumb, url, text, score.
"""
import time
import httpx
import numpy as np
from embedders import make_embedder


class HybridRetriever:
    def __init__(self, embedding_cfg, build_local, supabase_url="", supabase_key="", timeout_s=8.0, cooldown_s=120):
        self.emb = make_embedder(embedding_cfg)
        self.dim = int(embedding_cfg.get("dim", 1024))
        self.url = supabase_url.rstrip("/"); self.key = supabase_key
        self.timeout = httpx.Timeout(timeout_s, connect=min(4.0, timeout_s))
        self.cooldown_s, self._build_local = cooldown_s, build_local
        self._local = None
        self.down_until = 0.0
        self.last_error = ""
        self.last_backend = ""          # "supabase" or "in-memory", for the page to show

    @property
    def configured(self):
        return bool(self.url and self.key)

    @property
    def local_chunk_count(self):
        return len(self._local.chunks) if self._local is not None else None

    # ---------------------------------------------------------------- supabase
    def _rpc(self, vec, k):
        r = httpx.post(f"{self.url}/rest/v1/rpc/match_chunks", timeout=self.timeout,
                       headers={"apikey": self.key, "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
                       json={"query_embedding": [float(x) for x in vec], "match_count": int(k)})
        r.raise_for_status()
        rows = r.json()
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Supabase returned no rows (empty table or access policy)")
        return [dict(breadcrumb=x["breadcrumb"], url=x["url"], text=x["text"], score=float(x.get("similarity", 0.0)))
                for x in rows]

    def check(self):
        """Probe Supabase. True if it answers with rows. Updates the cooldown either way."""
        if not self.configured:
            self.last_error = "Supabase is not configured"; return False
        probe = np.zeros(self.dim, dtype=np.float32); probe[0] = 1.0
        try:
            self._rpc(probe, 1); self.down_until = 0.0; self.last_error = ""; return True
        except Exception as e:
            self.down_until = time.time() + self.cooldown_s
            self.last_error = f"{type(e).__name__}: {str(e)[:120]}"; return False

    # ---------------------------------------------------------------- in-memory
    def _local_search(self, qvec, k):
        if self._local is None:
            self._local = self._build_local()                 # fetches/reads the pages and loads cached embeddings
        sims = self._local.vecs @ qvec
        order = np.argsort(-sims)[:k]
        return [dict(self._local.chunks[j], score=float(sims[j]), chunk_index=int(j)) for j in order]

    # ---------------------------------------------------------------- public
    def search(self, question, k=5):
        qvec = self.emb.embed([question], "query")[0]
        if self.configured and time.time() >= self.down_until:
            try:
                out = self._rpc(qvec, k); self.last_backend = "supabase"; self.last_error = ""; return out
            except Exception as e:
                self.down_until = time.time() + self.cooldown_s
                self.last_error = f"{type(e).__name__}: {str(e)[:120]}"
        self.last_backend = "in-memory"
        return self._local_search(qvec, k)
