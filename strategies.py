"""Chunking strategies. Each returns a list of dicts: {url, title, breadcrumb, text, tokens}.
Add a strategy: write a function (raw, rel_path, cfg) -> list[dict] and register it in STRATEGIES."""
import chunker as ck
from chunker import count_tokens, source_path_to_url


def heading(raw, rel, cfg):
    title, chunks = ck.chunk_document(
        raw, rel.rsplit("/", 1)[-1],
        min_tokens=cfg.get("min_tokens", ck.MIN_TOKENS),
        target_max=cfg.get("target_max", ck.TARGET_MAX),
        hard_max=cfg.get("hard_max", ck.HARD_MAX))
    url = source_path_to_url(rel)
    return [dict(url=url, title=title, breadcrumb=c.breadcrumb, text=c.text, tokens=c.tokens) for c in chunks]


def fixed(raw, rel, cfg):
    """Fixed-size token windows with overlap over the cleaned body, ignoring headings."""
    size, overlap = int(cfg.get("size", 400)), int(cfg.get("overlap", 50))
    meta, body = ck.split_front_matter(raw)
    title = str(meta.get("title") or rel.rsplit("/", 1)[-1])
    body = ck.clean(body)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        ids = enc.encode(body)
        pieces = [enc.decode(ids[i:i + size]) for i in range(0, max(1, len(ids)), size - overlap)
                  if ids[i:i + size]]
    except Exception:                                    # offline fallback: ~0.75 words per token
        words = body.split(); w, o = int(size * 0.75), int(overlap * 0.75)
        pieces = [" ".join(words[i:i + w]) for i in range(0, max(1, len(words)), w - o) if words[i:i + w]]
    url = source_path_to_url(rel)
    return [dict(url=url, title=title, breadcrumb=title, text=p, tokens=count_tokens(p)) for p in pieces]


STRATEGIES = {"heading": heading, "fixed": fixed}
