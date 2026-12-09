"""Answer generation: question + retrieved chunks -> grounded, cited answer (Claude API, forced tool call)."""
import hashlib, json, os, re, sqlite3, time
from pathlib import Path
from prompts import (ANSWER_TOOL, PROMPT_VERSION, SYSTEM_PROMPT, build_user_message)

CACHE = Path(os.getenv("ANSWER_CACHE", ".cache/answers.sqlite"))
# USD per million tokens (input, output). EDIT to the current price of the model you use; used only for the cost column.
PRICES = {"claude-sonnet-5-5": (3.0, 15.0), "claude-haiku-5-5": (1.0, 5.0), "claude-opus-5-5": (5.0, 25.0)}


class Generator:
    def __init__(self, model="claude-sonnet-5-5", temperature=0.0, max_tokens=700, client=None, timeout_s=30.0):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        if client is None:
            import anthropic
            # timeout_s: give up on a stalled call after this many seconds (default SDK timeout is 10 minutes).
            # max_retries=0: the retry loop below already retries, so the SDK must not multiply the wait.
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=0)   # reads ANTHROPIC_API_KEY
        self.client = client
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(CACHE)
        self.db.execute("create table if not exists a (k text primary key, v text)")
        self.api_calls = 0
        self.auto_tool = False

    def _key(self, user_msg):
        s = json.dumps([self.model, self.temperature, self.max_tokens, PROMPT_VERSION, SYSTEM_PROMPT, user_msg])
        return hashlib.sha256(s.encode()).hexdigest()

    def answer(self, question, chunks):
        user_msg = build_user_message(question, chunks)
        key = self._key(user_msg)
        row = self.db.execute("select v from a where k=?", (key,)).fetchone()
        if row:
            out = json.loads(row[0]); out["cached"] = True; return self._check(out, len(chunks))
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT,
                  messages=[{"role": "user", "content": user_msg}],
                  tools=[ANSWER_TOOL], tool_choice=({"type": "auto"} if self.auto_tool else {"type": "tool", "name": ANSWER_TOOL["name"]}))
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        t0 = time.time()
        for parse_try in range(2):                      # one extra try if the reply is unusable
            for attempt in range(5):
                try:
                    resp = self.client.messages.create(**kw); break
                except Exception as e:
                    # Some SDK versions/models do not accept `temperature`: drop it once and retry immediately.
                    if "temperature" in str(e) and "temperature" in kw:
                        print("   note: temperature not accepted by this SDK/model; continuing without it")
                        kw.pop("temperature"); self.temperature = None; continue
                    # Some models do not support a forced tool call: fall back to automatic tool choice.
                    if "tool_choice" in str(e) and kw.get("tool_choice", {}).get("type") != "auto":
                        print("   note: forced tool_choice not supported by this model; using automatic tool choice")
                        kw["tool_choice"] = {"type": "auto"}; self.auto_tool = True; continue
                    if isinstance(e, TypeError): raise
                    if attempt == 4: raise
                    time.sleep(min(30, 2 ** attempt * 2)); print(f"   retry after error: {str(e)[:90]}")
            self.api_calls += 1
            block = next((b for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
            raw = dict(block.input) if block else self._from_text(resp)
            data, problem = self._normalise(raw)
            if problem is None: break
            print(f"   unusable reply ({problem}); " + ("retrying once" if parse_try == 0 else "recording as error"))
        if problem is not None:
            data["status"] = "error"; data["missing"] = (data.get("missing") or "") + f" [{problem}]"
        pin, pout = PRICES.get(self.model, (0.0, 0.0))
        data.update(latency_s=round(time.time() - t0, 2), input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    cost_usd=round((resp.usage.input_tokens * pin + resp.usage.output_tokens * pout) / 1e6, 5),
                    model=self.model, prompt_version=PROMPT_VERSION, cached=False)
        if data["status"] != "error":                  # never cache a failed reply, so a re-run tries again
            self.db.execute("insert or replace into a values (?,?)", (key, json.dumps(data))); self.db.commit()
        return self._check(data, len(chunks))

    @staticmethod
    def _normalise(d):
        """Repair small schema slips. Returns (dict, problem_or_None)."""
        d = dict(d or {})
        st = str(d.get("status", "")).strip().lower().replace(" ", "_").replace("-", "_")
        d["status"] = {"answer": "answered", "found": "answered", "unanswered": "not_found", "notfound": "not_found"}.get(st, st)
        d["answer"] = d["answer"] if isinstance(d.get("answer"), str) else ""
        cits = d.get("citations", [])
        cits = cits if isinstance(cits, list) else [cits]
        clean = []
        for c in cits:
            try: clean.append(int(str(c).strip("[] ")))
            except ValueError: pass
        d["citations"] = sorted(set(clean))
        for k in ("missing", "redirect"):
            d[k] = d[k] if isinstance(d.get(k), str) else ""
        problem = None
        if d["status"] not in ("answered", "partial", "not_found"): problem = f"invalid status {d['status']!r}"
        elif not d["answer"].strip(): problem = "empty answer"
        return d, problem

    @staticmethod
    def _from_text(resp):
        """Fallback when the model answers in plain text instead of calling the tool: look for a JSON object."""
        text = "".join(getattr(b, "text", "") for b in resp.content)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            d = json.loads(m.group(0)); d.setdefault("citations", []); d.setdefault("missing", ""); d.setdefault("redirect", "")
            if "status" in d and "answer" in d: return d
        except Exception:
            pass
        return {"status": "error", "answer": text.strip(), "citations": [], "redirect": "",
                "missing": "model returned no tool call and no parsable JSON"}

    @staticmethod
    def _check(d, n_sources):
        """Cheap automatic format checks. They flag problems; they do not prove the answer is faithful."""
        flags, text = [], d.get("answer", "")
        cited = {int(x) for x in re.findall(r"\[(\d+)\]", text)}
        listed = set(d.get("citations", []))
        if any(c < 1 or c > n_sources for c in cited | listed): flags.append("citation_out_of_range")
        if cited != listed: flags.append("citation_list_mismatch")
        if d.get("status") in ("answered", "partial") and not cited: flags.append("no_citations")
        if d.get("status") == "not_found" and cited: flags.append("citations_on_not_found")
        if d.get("status") not in ("answered", "partial", "not_found"): flags.append("error_reply")
        d["flags"] = ";".join(flags)
        return d
