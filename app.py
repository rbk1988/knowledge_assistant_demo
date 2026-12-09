"""Chat UI for the Enterprise Knowledge Assistant.   streamlit run app.py

Uses exactly the retrieval and answer code that was evaluated (Retriever, Generator, answer_v2,
top_k from generation.yaml), so what you see here is what the scorecard measured.
Each question is answered on its own: follow-up questions do not see earlier turns.

Local: needs ANTHROPIC_API_KEY and VOYAGE_API_KEY (and HANDBOOK_REPO) in .env.
Hosted: put the same keys, plus the optional ones below, in the host's secrets (see DEPLOY.md):
  APP_ACCESS_CODE        shared code people must enter (leave unset for no code)
  SUPABASE_URL, SUPABASE_ANON_KEY   search the Supabase database first (read-only key); falls back to the in-memory index
  HANDBOOK_REF           git commit or tag of the handbook repo to fetch pages from (pin it; default: main)
  SESSION_QUESTION_CAP   questions allowed per browser session (0 or unset = unlimited)
  DAILY_QUESTION_CAP     questions allowed per day across everyone (0 or unset = unlimited)
"""
import sqlite3, threading
_connect = sqlite3.connect          # Streamlit runs each session in its own thread; the caches are shared.
sqlite3.connect = lambda *a, **k: _connect(*a, **{**k, "check_same_thread": False})

import hmac, os, time
from datetime import date
from pathlib import Path
import streamlit as st
import yaml

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                      # hosts run from the repo root; the config and caches live next to this file

from dotenv import load_dotenv
load_dotenv()


def secret(name, default=""):
    """Environment first, then the host's secrets store (st.secrets raises when there is none)."""
    if os.environ.get(name): return os.environ[name]
    try: return str(st.secrets[name])
    except Exception: return default


for _k in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY"):          # the SDKs read these from the environment
    if not os.environ.get(_k) and secret(_k): os.environ[_k] = secret(_k)

# On a host there is no .cache: use the small embeddings file shipped in deploy/ (see make_deploy_cache.py).
_SHIPPED = HERE / "deploy" / "embeddings.sqlite"
if not os.environ.get("EMBED_CACHE") and not (HERE / ".cache" / "embeddings.sqlite").exists() and _SHIPPED.exists():
    os.environ["EMBED_CACHE"] = str(_SHIPPED)

import windows_compat  # noqa: F401,E402  (must come before voyageai/supabase calls)
from generate import Generator  # noqa: E402
from hybrid_retriever import HybridRetriever  # noqa: E402
from pages import PAGES  # noqa: E402
from prompts import PROMPT_VERSION  # noqa: E402
from retrieval import Retriever  # noqa: E402

CONFIG = "generation.yaml"
DATA_ROOT = HERE / "data" / "handbook"      # the 15 page files, same layout as the handbook repo
EXPECTED_CHUNKS = 406                       # chunk count of the evaluated corpus
LOCK = threading.Lock()
MAX_QUESTION_CHARS = 500
EXAMPLES = [
    "How do I add a newborn to my health insurance in India?",
    "What is Bildungsurlaub and how many days do I get?",
    "I'm in Spain and have been off sick for a week. How is my sick pay worked out, and does GitLab's own sick policy add anything?",
    "How much does GitLab contribute to my HSA each month?",
]
BADGE = {"answered": ("Answered", "green"), "partial": ("Partly answered", "orange"),
         "not_found": ("Not in the handbook pages I have", "gray"), "error": ("Something went wrong", "red")}

st.set_page_config(page_title="GitLab Handbook assistant", page_icon=":books:", layout="centered")


def int_secret(name):
    try: return max(0, int(secret(name, "0") or 0))
    except ValueError: return 0


def gate():
    """Optional shared access code. Stops the script until the right code is entered."""
    code = secret("APP_ACCESS_CODE")
    if not code or st.session_state.get("authed"): return
    st.title("GitLab Handbook assistant")
    entered = st.text_input("Access code", type="password", help="Ask the person who invited you.")
    if entered:
        if hmac.compare_digest(entered.encode(), code.encode()):
            st.session_state["authed"] = True; st.rerun()
        time.sleep(1); st.error("That code is not right.")
    st.stop()


@st.cache_resource
def usage():
    return {"day": date.today(), "n": 0}


def take_daily_slot(cap):
    """True if today's total across all visitors is still under the cap (0 = no cap)."""
    if not cap: return True
    with LOCK:
        u = usage()
        if u["day"] != date.today(): u["day"], u["n"] = date.today(), 0
        if u["n"] >= cap: return False
        u["n"] += 1; return True


RAW_BASE = "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/{ref}/{path}"
PAGE_CACHE = HERE / ".pages_cache"


def _fetch_page(rel):
    """Download one page from the public handbook repo (pinned by HANDBOOK_REF) and keep a local copy."""
    import urllib.parse, urllib.request
    ref = secret("HANDBOOK_REF", "main")
    dest = PAGE_CACHE / ref.replace("/", "_") / rel
    if dest.exists(): return dest.read_text(encoding="utf-8")
    url = RAW_BASE.format(ref=urllib.parse.quote(ref, safe=""), path=urllib.parse.quote(rel))
    req = urllib.request.Request(url, headers={"User-Agent": "handbook-assistant-demo"})
    with urllib.request.urlopen(req, timeout=30) as r: text = r.read().decode("utf-8")
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(text, encoding="utf-8")
    return text


def load_docs():
    """Pages come from, in order: HANDBOOK_REPO (a local clone), data/handbook (if present), else the public handbook
    repo over HTTPS, so the project repo itself does not need to contain any handbook text."""
    root = os.environ.get("HANDBOOK_REPO") or (str(DATA_ROOT) if DATA_ROOT.exists() else "")
    docs = []
    for pid, rel in PAGES:
        if root:
            p = Path(root) / rel
            if not p.exists(): raise FileNotFoundError(f"missing page file: {p}")
            docs.append((pid, rel, p.read_text(encoding="utf-8")))
        else:
            docs.append((pid, rel, _fetch_page(rel)))
    return docs


@st.cache_resource(show_spinner="Starting up ...")
def load_engine():
    cfg = yaml.safe_load(open(CONFIG)); r, g = cfg["retrieval"], cfg["generation"]

    def build_local():                                       # only runs if Supabase is unavailable
        return Retriever(load_docs(), r["chunking"], r["embedding"], r.get("include_breadcrumb", True))

    ret = HybridRetriever(r["embedding"], build_local, secret("SUPABASE_URL"),
                          secret("SUPABASE_ANON_KEY") or secret("SUPABASE_SERVICE_KEY"))
    ret.check()                                              # is the Supabase project awake?
    return cfg, ret, Generator(**g), len(PAGES)


def answer_question(question, ret, gen, k):
    """Retrieve, answer, and return everything the page needs. Never raises: errors come back as status 'error'."""
    t0 = time.time()
    try:
        with LOCK:
            chunks = ret.search(question, k)
            d = gen.answer(question, chunks)
    except Exception as e:                                   # network, key or rate-limit problems
        return dict(status="error", answer=f"The assistant could not answer ({type(e).__name__}: {str(e)[:120]}). Try again.",
                    citations=[], missing="", redirect="", flags="", chunks=[], seconds=round(time.time() - t0, 1), cost=0.0, cached=False, backend="")
    return dict(status=d.get("status", "error"), answer=d.get("answer", ""), citations=d.get("citations", []),
                missing=d.get("missing", ""), redirect=d.get("redirect", ""), flags=d.get("flags", ""), chunks=chunks,
                seconds=d.get("latency_s") or round(time.time() - t0, 1), cost=d.get("cost_usd") or 0.0, cached=bool(d.get("cached")), backend=ret.last_backend)


def render(res):
    label, color = BADGE.get(res["status"], BADGE["error"])
    st.badge(label, color=color)
    st.markdown(res["answer"])
    if res["missing"] and res["status"] != "answered":
        st.markdown(f"**Not covered in the pages I have:** {res['missing']}")
    if res["redirect"] and res["status"] != "answered":
        st.markdown(f"**Where to look instead:** {res['redirect']}")
    chunks, cited = res["chunks"], set(res["citations"])
    if chunks and st.session_state.get("show_sources", True):
        order = [j for j in range(1, len(chunks) + 1) if j in cited] + [j for j in range(1, len(chunks) + 1) if j not in cited]
        with st.expander(f"Sources ({len(cited)} cited, {len(chunks)} retrieved)"):
            for j in order:
                c = chunks[j - 1]
                tag = "cited" if j in cited else "retrieved, not cited"
                st.markdown(f"**[{j}] {c['breadcrumb']}** ({tag}, similarity {c['score']:.2f})  \n[{c['url']}]({c['url']})")
                st.caption(c["text"][:600] + (" ..." if len(c["text"]) > 600 else ""))
    bits = [f"{res['seconds']} s", f"${res['cost']:.3f}" + (" (cached)" if res["cached"] else "")]
    if res.get("backend"): bits.append(f"search: {res['backend']}")
    if res["flags"]: bits.append(f"format flags: {res['flags']}")
    st.caption(" | ".join(bits))


gate()
try:
    cfg, ret, gen, n_pages = load_engine()
except Exception as e:
    st.error(f"Start-up failed: {type(e).__name__}: {str(e)[:200]}. Check the page files and the keys.")
    st.stop()
k = cfg["retrieval"].get("top_k", 5)
SESSION_CAP, DAILY_CAP = int_secret("SESSION_QUESTION_CAP"), int_secret("DAILY_QUESTION_CAP")

st.title("GitLab Handbook assistant")
st.caption(f"Answers come only from {n_pages} handbook pages. Every factual sentence is cited, "
           "and if the pages do not say, it says so. Each question is answered on its own.")
with st.sidebar:
    st.subheader("Settings in use")
    st.write(f"Model: `{cfg['generation']['model']}`  \nPrompt: `{PROMPT_VERSION}`  \nSections retrieved per question: `{k}`")
    if ret.last_backend: backend = "Supabase pgvector" if ret.last_backend == "supabase" else "in-memory index (Supabase not used)"
    elif ret.configured and time.time() >= ret.down_until: backend = "Supabase pgvector"
    else: backend = "in-memory index (Supabase unavailable)"
    st.write(f"Search: {backend}")
    if ret.local_chunk_count not in (None, EXPECTED_CHUNKS):
        st.warning(f"{ret.local_chunk_count} sections loaded locally; the evaluated corpus had {EXPECTED_CHUNKS}. Results may differ "
                   "from the scorecard (check that tiktoken is installed).")
    st.checkbox("Show sources under each answer", value=True, key="show_sources")
    if st.button("Clear conversation"): st.session_state.pop("history", None); st.rerun()
    st.caption("Evaluated on 163 questions: 95.9% of answers had no unsupported claim and all 17 unanswerable questions were refused.")
    st.caption("Unofficial demo, not affiliated with GitLab. Content comes from the public GitLab Handbook (handbook.gitlab.com). "
               "Answers can be wrong: check the cited source before acting on one. Questions are sent to Anthropic and Voyage AI.")

history = st.session_state.setdefault("history", [])
for m in history:
    with st.chat_message("user"): st.write(m["question"])
    with st.chat_message("assistant"): render(m["result"])

picked = None
if not history:
    st.write("Try one:")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}", use_container_width=True): picked = ex
typed = st.chat_input("Ask about the handbook pages ...")
question = (typed or picked or "").strip()
if question:
    if len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    elif SESSION_CAP and st.session_state.get("asked", 0) >= SESSION_CAP:
        st.info(f"This session has reached its limit of {SESSION_CAP} questions. Please ask the person who invited you for more.")
    elif not take_daily_slot(DAILY_CAP):
        st.info("The demo has reached today's question limit. Please try again tomorrow.")
    else:
        with st.chat_message("user"): st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the handbook and writing the answer ..."):
                res = answer_question(question, ret, gen, k)
            render(res)
        history.append({"question": question, "result": res}); st.session_state["asked"] = st.session_state.get("asked", 0) + 1
