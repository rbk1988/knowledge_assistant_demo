"""Load -> clean -> chunk. No network, so it can be tested and inspected on its own."""
import hashlib, re
from dataclasses import dataclass

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def count_tokens(s: str) -> int:
        return len(_enc.encode(s))
except Exception:  # offline fallback: rough estimate
    def count_tokens(s: str) -> int:
        return max(1, len(s) // 4)

MIN_TOKENS, TARGET_MAX, HARD_MAX = 120, 600, 800


@dataclass
class Chunk:
    index: int
    breadcrumb: str
    section: str
    anchor: str
    text: str
    tokens: int


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def source_path_to_url(path: str) -> str:
    p = re.sub(r"^content/", "", path)
    p = re.sub(r"\.md$", "", p)
    p = re.sub(r"/?_index$", "", p)
    return f"https://handbook.gitlab.com/{p}/"


def split_front_matter(raw: str):
    """Return (meta dict, body). Supports YAML (---) and TOML (+++)."""
    m = re.match(r"^(---|\+\+\+)\s*\n(.*?)\n\1\s*\n", raw, re.S)
    if not m:
        return {}, raw
    fm, body = m.group(2), raw[m.end():]
    try:
        if m.group(1) == "---":
            import yaml
            meta = yaml.safe_load(fm) or {}
        else:
            import tomllib
            meta = tomllib.loads(fm)
    except Exception:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), body


def clean(body: str) -> str:
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)                 # HTML comments
    body = re.sub(r"\{\{<\s*/?[^>]*?>\}\}", "", body, flags=re.S)      # {{< shortcode >}}
    body = re.sub(r"\{\{%\s*/?[^%]*?%\}\}", "", body, flags=re.S)      # {{% shortcode %}}
    body = re.sub(r"\{\{[^}]*\}\}", "", body)                          # leftover {{ ... }}
    body = re.sub(r"\{#[^}]*\}", "", body)                             # heading ids {#id}
    # Line breaks and block-level tags separate words, so they become newlines, never nothing.
    # (Deleting <br> glued diagram labels together: "compensation<br>effective" -> "compensationeffective".)
    body = re.sub(r"<br\b[^>]*>", "\n", body, flags=re.I)
    body = re.sub(r"</?(?:div|p|details|summary|center)\b[^>]*>", "\n", body, flags=re.I)
    body = re.sub(r"</?span\b[^>]*>", "", body, flags=re.I)           # inline: no separator
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def slug(s: str) -> str:
    s = re.sub(r"[^\w\s-]", "", s.lower()).strip()
    return re.sub(r"[\s_]+", "-", s)


def split_sections(body: str, title: str):
    """Split on markdown headings (ignoring ones inside code fences).
    Returns list of (breadcrumb, heading, anchor, text)."""
    sections, stack, buf = [], [], []
    cur_heading, in_fence = title, False

    def flush():
        text = "\n".join(buf).strip()
        if text:
            crumb = " > ".join([title] + [h for _, h in stack])
            sections.append((crumb, cur_heading, slug(cur_heading), text))

    for line in body.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if m:
            flush(); buf.clear()
            level, head = len(m.group(1)), m.group(2).strip()
            stack[:] = [(l, h) for l, h in stack if l < level] + [(level, head)]
            cur_heading = head
        else:
            buf.append(line)
    flush()
    return sections


def split_blocks(text: str):
    """Paragraph-like blocks; keep fenced code and tables whole."""
    blocks, cur, in_fence = [], [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if cur: blocks.append("\n".join(cur)); cur = []
        else:
            cur.append(line)
    if cur: blocks.append("\n".join(cur))
    return blocks


def split_large(text: str, target_max: int = TARGET_MAX, hard_max: int = HARD_MAX):
    """Pack blocks up to target_max tokens. A single oversized block (e.g. a huge table)
    is split by lines as a last resort."""
    parts, cur, cur_t = [], [], 0
    for b in split_blocks(text):
        bt = count_tokens(b)
        if bt > hard_max:
            if cur: parts.append("\n\n".join(cur)); cur, cur_t = [], 0
            acc, acc_t = [], 0
            for ln in b.split("\n"):
                lt = count_tokens(ln)
                if acc and acc_t + lt > target_max:
                    parts.append("\n".join(acc)); acc, acc_t = [], 0
                acc.append(ln); acc_t += lt
            if acc: parts.append("\n".join(acc))
            continue
        if cur and cur_t + bt > target_max:
            parts.append("\n\n".join(cur)); cur, cur_t = [], 0
        cur.append(b); cur_t += bt
    if cur: parts.append("\n\n".join(cur))
    return parts


def chunk_document(raw: str, fallback_title: str, min_tokens: int = MIN_TOKENS,
                   target_max: int = TARGET_MAX, hard_max: int = HARD_MAX):
    meta, body = split_front_matter(raw)
    title = str(meta.get("title") or fallback_title)
    sections = split_sections(clean(body), title)

    # 1) merge tiny sections into the next one (so no chunk is just a heading)
    merged, carry = [], None
    for crumb, head, anc, text in sections:
        if carry:
            c_crumb, c_head, c_anc, c_text = carry
            text = f"{c_text}\n\n{head}\n{text}"
            crumb, head, anc = c_crumb, c_head, c_anc
            carry = None
        if count_tokens(text) < min_tokens:
            carry = (crumb, head, anc, text)
        else:
            merged.append((crumb, head, anc, text))
    if carry:
        if merged:
            c, h, a, t = merged[-1]
            merged[-1] = (c, h, a, f"{t}\n\n{carry[1]}\n{carry[3]}")
        else:
            merged.append(carry)

    # 2) split oversized sections, 3) emit chunks
    chunks, i = [], 0
    for crumb, head, anc, text in merged:
        parts = split_large(text, target_max, hard_max) if count_tokens(text) > target_max else [text]
        for part in parts:
            chunks.append(Chunk(i, crumb, head, anc, part, count_tokens(part)))
            i += 1
    return title, chunks
