"""M2: structured fact memory (Group G08).

Design in one line: the bot keeps a small table of *typed case facts* taken only from
what the user said, and feeds the best of them both to the prompt (MEMORY) and to the
retrieval query (retrieval_hint).

Why the retrieval hint matters more than the prompt text
--------------------------------------------------------
The decisive fact in a T3/T4 conversation sits in turn 1, outside the M0 2-turn window,
so the BM25 query built from the last message alone never surfaces the right section.
Putting the stored facts back into the query fixes retrieval itself; putting them in
MEMORY only helps the model once the right document is already in front of it.

Scoring (Lecture 10): score = ALPHA*relevance + BETA*recency + GAMMA*importance,
with a penalty for facts the user attributed to somebody else ("my teammate's section").

Everything tunable is an environment variable so the Step 5 memory experiment is a
one-line change and never touches harness/:
    QA_M2_TOPK           facts read back per turn              (default 8)
    QA_M2_HINT_FACTS     facts pushed into the query           (default 3)
    QA_M2_HINT           0 disables the retrieval hint         (default 1)
    QA_M2_ALPHA/BETA/GAMMA   scoring weights                   (0.40 / 0.25 / 0.35)
    QA_M2_OTHER_PENALTY  multiplier for another person's facts (default 0.35)
    QA_M2_LLM            1 turns on the backbone extractor     (default 0, rules only)
"""
from __future__ import annotations

import json
import math
import os
import re

from .base import Memory, MemoryRead


# --------------------------------------------------------------------- knobs
def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


ALPHA = _f("QA_M2_ALPHA", 0.40)                 # relevance to the current question
BETA = _f("QA_M2_BETA", 0.25)                   # recency
GAMMA = _f("QA_M2_GAMMA", 0.35)                 # importance of the fact type
TOP_K = _i("QA_M2_TOPK", 8)
HINT_FACTS = _i("QA_M2_HINT_FACTS", 3)
HINT_CHARS = _i("QA_M2_HINT_CHARS", 300)
USE_HINT = os.environ.get("QA_M2_HINT", "1") != "0"
USE_LLM = os.environ.get("QA_M2_LLM", "0") == "1"
OTHER_PENALTY = _f("QA_M2_OTHER_PENALTY", 0.35)
RECENCY_DECAY = _f("QA_M2_DECAY", 0.35)

# How much each fact type is worth before relevance and recency are applied.
IMPORTANCE = {
    "section_ref": 1.00,   # "section 460 of the PPC"  -> also a doc id
    "case_ref": 1.00,      # "Cr. Acquittal Appeal 443 of 2017" -> also a doc id
    "subject": 0.90,       # the legal topic the user opened with
    "offence": 0.80,       # theft, house-breaking, breach of trust ...
    "party_role": 0.75,    # clerk, servant, tenant, bailee ... (legally operative)
    "act_ref": 0.70,       # an Act named without a section
    "time": 0.65,          # night / 3 a.m.  (changes PPC-454 into PPC-457)
    "date": 0.60,
    "amount": 0.45,
    "party": 0.40,         # "my neighbour" - kept, but never pushed into retrieval
    "place": 0.35,
}
# Only these types are allowed to steer the retriever; the rest are prompt-only.
HINT_TYPES = ("section_ref", "case_ref", "subject", "offence", "party_role", "act_ref")

_STOP = set(
    "a an the and or of to in on at for with by from as is are was were be been being it its this that these "
    "those i me my we our you your he she they them his her their there here what which who whom whose when "
    "where why how do does did done have has had having can could should would shall will may might must not "
    "no yes if then than so such about into over under above after before during while also very just only "
    "some any more most other another please tell told say said need want help still already get got "
    "give given take taken make made know known think thought like really much many thing things matter case "
    "section sections act code ordinance law laws".split()
)


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP and len(w) > 1]


# ------------------------------------------------------------- corpus index
# Built once per process, lazily, so importing this module never needs the corpus.
_INDEX: dict | None = None

_ACT_ALIASES = {
    "pakistan penal code": "PPC", "penal code": "PPC", "ppc": "PPC",
    "contract act": "CA",
    "code of civil procedure": "CPC", "civil procedure code": "CPC",
    "civil procedure": "CPC", "cpc": "CPC",
    "transfer of property act": "TPA", "transfer of property": "TPA", "tpa": "TPA",
    "specific relief act": "SRA", "specific relief": "SRA", "sra": "SRA",
    "arms act": "AA",
    "limitation act": "LA",
}
_ALIAS_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in _ACT_ALIASES), key=len, reverse=True)) + r")\b", re.I
)


def _index_corpus() -> dict:
    """doc id set, act_short -> full act name, and 'number/year' -> judgment ids."""
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    doc_ids: set[str] = set()
    act_name: dict[str, str] = {}
    cases: dict[str, list] = {}
    try:
        from harness.common import Corpus

        c = Corpus()
        doc_ids = set(c.docs)
        for d in c.docs.values():
            m = d.meta
            if d.kind == "statute":
                short = m.get("act_short")
                if short and short not in act_name:
                    act_name[short] = (m.get("act") or "").split(",")[0].strip()
            else:
                blob = str(m.get("case_no", "")) + " " + d.title
                for num, year in re.findall(r"(\d{1,5})\s*(?:of|/)\s*((?:19|20)\d{2})", blob):
                    cases.setdefault(str(int(num)) + "/" + year, []).append((d.doc_id, d.title.lower()))
    except Exception as e:  # the memory must never break a run because of the corpus
        print("[m2] corpus index unavailable (" + repr(e) + "); section ids will not be resolved")
    _INDEX = {"doc_ids": doc_ids, "act_name": act_name, "cases": cases}
    return _INDEX


def _act_short(text: str):
    m = _ALIAS_RE.search(text or "")
    return _ACT_ALIASES[m.group(1).lower()] if m else None


# ------------------------------------------------------------------ patterns
# The letter suffix must be attached to the digits ("375A", "337I", "54-A"). Allowing a
# space here made "section 54 of the ..." parse as section "54OF", which resolves to no
# document at all and silently loses the grounding the id was supposed to provide.
_SEC_NUM = re.compile(r"(?:\bsections?\b|\bsec\b\.?|\bu/s\b|\bs\.)\s*(\d{1,3}(?:-?[A-Za-z]{1,2})?)\b", re.I)
# A value the user is rejecting ("... not in the afternoon") must never become a fact.
_NEGATED = re.compile(r"(?:\bnot\b|\bno longer\b|\binstead of\b|\brather than\b|\bnever\b)[^.;?]{0,12}$", re.I)
_CASE_NO = re.compile(
    r"(cr(?:iminal)?\.?\s*(?:acquittal\s+)?appeal|civil\s+revision(?:\s+application)?|constitutional?\s+petition"
    r"|c\.p\.|suit|appeal|revision|petition)\s*(?:no\.?\s*)?(\d{1,5})\s*(?:of|/)\s*((?:19|20)\d{2})", re.I)
_CASE_TITLE = re.compile(
    r"\b([A-Z][\w.\-]*(?:\s+[A-Z][\w.\-]*){0,4})\s+v(?:s)?\.?\s+([A-Z][\w.\-]*(?:\s+[A-Z][\w.\-]*){0,4})")
_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
          r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)")
_DATE = re.compile(
    r"\b(\d{1,2}\s+" + _MONTH + r"\s+\d{4}|" + _MONTH + r"\s+\d{1,2},?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b", re.I)
_TIME = re.compile(
    r"\b(\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|\d{1,2}\s+(?:in the (?:morning|afternoon|evening)|at night)"
    r"|after sunset(?: and before sunrise)?|before sunrise|at night|midnight|early morning|late at night"
    r"|in the (?:morning|afternoon|evening)|during the day|daytime|night[- ]?time)\b", re.I)
_AMOUNT = re.compile(r"\b(?:rs\.?|rupees|pkr)\s*([\d,]+(?:\.\d+)?)\s*(lakh|crore|million|thousand)?\b", re.I)
_PLACE = re.compile(r"\bin\s+((?:[A-Z][\w\-]+)(?:[\s\-][A-Z][\w\-]+){0,3})\b")

_PARTY_ROLES = (
    "clerk", "servant", "employee", "agent", "bailee", "trustee", "carrier", "warehouse-keeper",
    "tenant", "landlord", "lessee", "lessor", "mortgagor", "mortgagee", "vendor", "purchaser",
    "buyer", "seller", "partner", "contractor", "builder", "banker", "broker", "attorney",
    "guardian", "minor", "public servant", "police officer", "accused", "complainant",
    "plaintiff", "defendant", "appellant", "respondent", "surety", "guarantor", "pledgee",
)
_PARTIES = ("neighbour", "neighbor", "uncle", "aunt", "brother", "sister", "father", "mother",
            "husband", "wife", "cousin", "friend", "colleague", "teammate", "supervisor", "client")
_OFFENCES = (
    "house-breaking", "house breaking", "housebreaking", "lurking house-trespass", "criminal trespass",
    "criminal breach of trust", "breach of trust", "breach of contract", "theft", "robbery", "dacoity",
    "extortion", "cheating", "forgery", "counterfeit", "murder", "qatl", "hurt", "grievous hurt",
    "kidnapping", "abduction", "wrongful restraint", "wrongful confinement", "defamation", "mischief",
    "misappropriation", "rioting", "unlawful assembly", "criminal intimidation", "adulteration",
    "specific performance", "perpetual injunction", "temporary injunction", "injunction", "rescission",
    "rectification", "declaratory decree", "possession of property", "mortgage", "lease", "gift",
    "sale of immovable property", "easement", "limitation", "condonation of delay", "ex parte decree",
    "execution of decree", "res judicata", "plaint", "written statement", "summons", "appeal",
    "revision", "review", "consideration", "void agreement", "voidable", "coercion", "undue influence",
    "misrepresentation", "fraud", "bailment", "pledge", "indemnity", "guarantee", "arms licence",
    "unlicensed weapon", "prohibited bore", "intoxicated", "intoxication",
)
_OFFENCE_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(o) for o in _OFFENCES), key=len, reverse=True)) + r")\b", re.I)

_SUBJECT_RE = re.compile(
    r"(?:matter|case|question|query|dispute|problem|issue|note|research note|case note|advice|help)\s+"
    r"(?:about|on|regarding|concerning|relating to|related to|in respect of)\s+(.{4,220}?)(?=[.;?]|$)", re.I)
_SUBJECT_RE2 = re.compile(
    r"(?:i (?:am|'m) (?:preparing|writing|working on|researching)|i have been given|"
    r"i need (?:help|advice) (?:with|on))\s+(?:a |an |the )?(.{4,220}?)(?=[.;?]|$)", re.I)

_CORRECTION = re.compile(
    r"\b(sorry|apolog\w*|actually|correction|i made a mistake|i was wrong|that was wrong|i meant|"
    r"i gave you the wrong|let me correct|to correct|not .{1,40}? but|instead of|rather than|scratch that)\b",
    re.I)
_OTHER_OWNER = re.compile(
    r"\b(my (?:teammate|colleague|partner|friend|brother|sister|supervisor|classmate|opponent)s?|"
    r"the other (?:group|side|party|student)|opposing counsel)\b", re.I)
_MINE_ONLY = re.compile(r"\b(my (?:own )?section|only my|not my (?:teammate|colleague|partner)|looking only at my)\b", re.I)
# meta / chit-chat turns that must never produce a fact
_CHITCHAT = re.compile(
    r"^\W*(?:please\s+)?(?:keep (?:it|your answer)|be brief|short answer|thanks|thank you|ok|okay|got it|"
    r"noted|continue|go on|i (?:also )?need the (?:exact )?citation|answer in|reply in)", re.I)


# ------------------------------------------------------------------- memory
class FactMemory(Memory):
    code = "M2"
    backend = None          # set by LegalAgent (same backbone, same seed)
    seed = 13

    def __init__(self):
        self.facts: dict[str, list[dict]] = {}
        self.last_act: dict[str, str] = {}      # last Act named in a session, for a bare "section 17"

    # ---------------------------------------------------------------- reset
    def reset(self, session_id):
        self.facts[session_id] = []
        self.last_act.pop(session_id, None)

    # ----------------------------------------------------------------- read
    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        live = [f for f in self.facts.get(session_id, []) if not f.get("superseded_by")]
        if not live:
            return MemoryRead()
        qwords = set(_words(query))
        now = max(f["turn"] for f in live)
        ranked = sorted(
            ((self._score(f, qwords, now), f) for f in live),
            key=lambda sf: (-sf[0], -sf[1]["turn"]),
        )

        header = "Case facts the user gave earlier in this conversation:"
        used = count_tokens(header) + 1
        lines, kept, ids = [], [], []
        for score, f in ranked[:TOP_K]:
            line = _render(f)
            cost = count_tokens(line) + 1
            if used + cost > budget_tokens:
                break
            used += cost
            lines.append(line)
            kept.append(dict({k: v for k, v in f.items() if k != "words"}, read_score=round(score, 3)))
            if f.get("doc_id"):
                ids.append(f["doc_id"])

        if not lines:
            return MemoryRead()
        return MemoryRead(
            text=header + "\n" + "\n".join(lines),
            doc_ids=list(dict.fromkeys(ids)),
            items=kept,
            retrieval_hint=_hint(kept) if USE_HINT else "",
        )

    def _score(self, fact: dict, qwords: set, now: int) -> float:
        fwords = fact.get("words") or set(_words(fact["value"]))
        relevance = len(fwords & qwords) / max(1, len(fwords)) if fwords else 0.0
        recency = math.exp(-RECENCY_DECAY * max(0, now - fact["turn"]))
        importance = IMPORTANCE.get(fact["type"], 0.4)
        s = ALPHA * relevance + BETA * recency + GAMMA * importance
        if fact.get("owner") == "other":
            s *= OTHER_PENALTY
        if fact.get("corrected"):
            s *= 1.15          # the user went out of their way to fix this one
        return s

    # ---------------------------------------------------------------- write
    def write(self, session_id, turn, user_msg, answer, state):
        """Only the USER's words become facts. The bot's answer, the retrieved documents
        and everything else in graph state are deliberately never stored."""
        store = self.facts.setdefault(session_id, [])
        candidates = self._extract(session_id, turn, user_msg)
        if USE_LLM and self.backend is not None:
            candidates = candidates + self._extract_llm(turn, user_msg)

        is_correction = bool(_CORRECTION.search(user_msg or ""))
        # Only facts from EARLIER turns may be superseded. Without this, a correction turn
        # that mentions several values of one type ("at 3 at night, around 3 a.m., not in
        # the afternoon") lets each candidate supersede the previous one, and the value
        # left standing is the last one parsed rather than the one the user meant.
        prior_turn_facts = [f for f in store if f["turn"] < turn]
        written = []
        for c in candidates:
            c["words"] = set(_words(c["value"]))
            key = (c["type"], _norm(c["value"]))
            dup = next((f for f in store if not f.get("superseded_by")
                        and (f["type"], _norm(f["value"])) == key), None)
            if dup:                                   # same fact repeated: refresh recency only
                dup["turn"] = turn
                continue
            if is_correction:
                old = next((f for f in reversed(prior_turn_facts)
                            if f["type"] == c["type"] and not f.get("superseded_by")
                            and f.get("owner") == c.get("owner")), None)
                if old is not None:
                    old["superseded_by"] = turn
                    c["replaces"] = old["value"]
                    c["corrected"] = True
            store.append(c)
            written.append({k: v for k, v in c.items() if k != "words"})
        return written or [{"turn": turn, "stored": "nothing (no case fact in this message)"}]

    # ------------------------------------------------------------ extraction
    def _extract(self, session_id: str, turn: int, msg: str) -> list:
        if not msg or _CHITCHAT.match(msg.strip()):
            return []
        idx = _index_corpus()
        owner = "other" if (_OTHER_OWNER.search(msg) and not _MINE_ONLY.search(msg)) else "mine"
        out = []

        def add(ftype, value, at=None, **extra):
            value = re.sub(r"\s+", " ", str(value)).strip(" .,;:")
            if at is not None and _NEGATED.search(msg[max(0, at - 24): at]):
                return                       # "... not in the afternoon": a rejected value
            if value:
                item = {"type": ftype, "value": value, "turn": turn, "owner": owner,
                        "source": "rule", "doc_id": None}
                item.update(extra)
                out.append(item)

        # --- Act named anywhere in the message (remembered for a bare "section 17" later)
        act = _act_short(msg)
        if act:
            self.last_act[session_id] = act

        # --- section references -> doc ids
        for m in _SEC_NUM.finditer(msg):
            num = m.group(1).upper().replace("-", "")
            tail = msg[m.end(): m.end() + 90]
            short = _act_short(tail) or _act_short(msg) or self.last_act.get(session_id)
            full = idx["act_name"].get(short, "") if short else ""
            doc_id = (short + "-" + num) if short else None
            if doc_id and idx["doc_ids"] and doc_id not in idx["doc_ids"]:
                doc_id = None                         # never claim to have seen a section that does not exist
            add("section_ref", "section " + num + (" of the " + full if full else ""),
                doc_id=doc_id, number=num, act_short=short, act_name=full)

        # --- judgment references -> doc ids
        for m in _CASE_NO.finditer(msg):
            kind, num, year = m.group(1).strip(), m.group(2), m.group(3)
            cands = idx["cases"].get(str(int(num)) + "/" + year) or []
            doc_id = None
            if len(cands) == 1:
                doc_id = cands[0][0]
            elif cands:
                names = set(w for w in re.findall(r"[a-z]{4,}", msg.lower()))
                doc_id = max(cands, key=lambda c: len(names & set(re.findall(r"[a-z]{4,}", c[1]))))[0]
            add("case_ref", kind + " No. " + num + " of " + year, doc_id=doc_id)
        for m in _CASE_TITLE.finditer(msg):
            add("case_ref", m.group(1) + " v. " + m.group(2))

        # --- the legal subject the user opened with
        # The subject is the matter the user OPENS with, so it is only taken from turn 1.
        # Later turns re-use the same vocabulary ("the provision I am writing on: was its
        # current wording put in by a later law?") and would otherwise store the question
        # itself as a case fact, which costs a retrieval-hint slot and prompt tokens.
        # Measured: every subject fact in dev (55) and smoke (18) already came from turn 1.
        #
        # A named subject may legitimately be a single word ("sedition", "qatl-e-amd"),
        # so we require one content word, not three; that alone rejects "... about it".
        if turn == 1:
            for rx in (_SUBJECT_RE, _SUBJECT_RE2):
                m = rx.search(msg)
                if m and len(_words(m.group(1))) >= 1:
                    add("subject", m.group(1))
                    break

        for m in _OFFENCE_RE.finditer(msg):
            add("offence", m.group(1).lower(), at=m.start())
        for r in _PARTY_ROLES:
            if re.search(r"\b" + re.escape(r) + r"s?\b", msg, re.I):
                add("party_role", r)
        for p in _PARTIES:
            if re.search(r"\b" + re.escape(p) + r"\b", msg, re.I):
                add("party", p)
        for m in _TIME.finditer(msg):
            add("time", m.group(1), at=m.start())
        for m in _DATE.finditer(msg):
            add("date", m.group(1), at=m.start())
        for m in _AMOUNT.finditer(msg):
            add("amount", "Rs. " + m.group(1) + (" " + m.group(2) if m.group(2) else ""), at=m.start())
        if act and not any(o["type"] == "section_ref" for o in out):
            add("act_ref", idx["act_name"].get(act, act))
        m = _PLACE.search(msg)
        if m:
            add("place", m.group(1))

        # Last resort only: an opening turn that named no section, case, subject or offence
        # still has to leave the retriever something to work with. Running this check after
        # the other rules keeps the long, noisy fallback out of the normal path.
        anchored = {"section_ref", "case_ref", "subject", "offence"}
        if turn == 1 and not any(o["type"] in anchored for o in out) and len(_words(msg)) >= 6:
            add("subject", _first_clause(msg))

        return _dedupe_candidates(out)

    def _extract_llm(self, turn: int, msg: str) -> list:
        """Optional backbone extractor (QA_M2_LLM=1). Off by default: it costs one extra
        generation per turn, which the efficiency metric charges us for."""
        prompt = [
            {"role": "system", "content":
                "Extract case facts from the user's message. Reply with ONE JSON list and nothing else. "
                'Each item: {"type": one of [party,party_role,date,time,place,offence,amount,section_ref,'
                'subject], "value": "<short value>"}. Return [] when the message contains no case fact.'},
            {"role": "user", "content": msg},
        ]
        try:
            raw, _, _ = self.backend.generate(prompt, self.seed)
            m = re.search(r"\[.*\]", raw, re.S)
            items = json.loads(m.group(0)) if m else []
        except Exception:
            return []
        out = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and it.get("type") in IMPORTANCE and str(it.get("value", "")).strip():
                out.append({"type": it["type"], "value": str(it["value"])[:120], "turn": turn,
                            "owner": "mine", "source": "llm", "doc_id": None})
        return out


# ------------------------------------------------------------------ helpers
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip(" .,;:")


def _first_clause(msg: str) -> str:
    """A compact stand-in subject for a first turn with no 'about ...' phrase: the opening
    sentence reduced to content words, capped so it cannot flood the budget or the query."""
    sentence = re.split(r"(?<=[.?!])\s+", msg.strip())[0]
    return " ".join(_words(sentence)[:18])


def _dedupe_candidates(items: list) -> list:
    seen, out = set(), []
    for it in items:
        key = (it["type"], _norm(it["value"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _render(f: dict) -> str:
    label = f["type"].replace("_", " ")
    line = "- [turn " + str(f["turn"]) + "] " + label + ": " + f["value"]
    if f.get("doc_id"):
        line += " [" + f["doc_id"] + "]"
    if f.get("owner") == "other":
        line += " (belongs to another person, not the user)"
    if f.get("corrected"):
        line += " (corrected by the user; use this value)"
    return line


def _hint(kept: list) -> str:
    """Words added to the BM25 query. Section references are rendered as 'section N <Act>'
    so that the retriever's exact-section boost fires on the right statute."""
    parts = []
    for f in kept:
        if f["type"] not in HINT_TYPES or f.get("owner") == "other":
            continue
        if f["type"] == "section_ref":
            parts.append(("section " + str(f.get("number", "")) + " " + str(f.get("act_name", ""))).strip())
        else:
            parts.append(f["value"])
        if len(parts) >= HINT_FACTS:
            break
    return re.sub(r"\s+", " ", " ".join(parts))[:HINT_CHARS].strip()
