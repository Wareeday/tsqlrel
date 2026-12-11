"""Deterministic, seeded question perturbations.

Families
  typo_char        random character deletion / duplication / transposition
  typo_keyboard    replacement by an adjacent QWERTY key
  casing_punct     case and punctuation noise
  filler           polite / conversational prefix and suffix (meaning preserved)
  synonym          rule-based lexical substitution (+ optional WordNet)
  paraphrase_rule  rule-based syntactic rewrites ("How many" -> "What is the number of")
  word_swap        swap adjacent content words (MAY change meaning -> audit it)

Protected tokens (never edited): numbers, quoted strings, and capitalised words that are not
sentence-initial (likely database values / names). Meaning drift can still occur in
``word_swap`` and ``synonym``; use ``audit_sample`` and report the audit.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Callable

from .data import Example

FAMILIES = ["typo_char", "typo_keyboard", "casing_punct", "filler", "synonym", "paraphrase_rule", "word_swap"]

STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "with",
        "by", "at", "from", "that", "which", "what", "who", "how", "many", "each", "all", "than", "as"}

KEYB = {"q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok",
        "o": "ipl", "p": "ol", "a": "qsz", "s": "awdx", "d": "serfc", "f": "drtgv", "g": "ftyhb",
        "h": "gyujn", "j": "huikm", "k": "jiol", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv",
        "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk"}

SYN = {"show": "display", "list": "enumerate", "find": "locate", "give": "provide", "name": "title",
       "number": "count", "total": "overall", "largest": "biggest", "smallest": "tiniest",
       "highest": "greatest", "lowest": "least", "average": "mean", "older": "more aged", "younger": "less aged",
       "students": "pupils", "people": "persons", "countries": "nations", "cities": "towns",
       "employees": "staff members", "customers": "clients", "movies": "films", "singers": "vocalists",
       "teachers": "instructors", "different": "distinct", "return": "give back", "get": "obtain",
       "begin": "start", "city": "town", "country": "nation"}

PARAPHRASE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^how many ", re.I), "What is the number of "),
    (re.compile(r"^list (the )?", re.I), "Give me a list of the "),
    (re.compile(r"^show (me )?(the )?", re.I), "I would like to see the "),
    (re.compile(r"^what are the ", re.I), "Tell me the "),
    (re.compile(r"^find (the )?", re.I), "Can you find the "),
    (re.compile(r"^give me (the )?", re.I), "I need the "),
    (re.compile(r"^what is the ", re.I), "Could you tell me the "),
    (re.compile(r"^which ", re.I), "Tell me which "),
]

FILLER_PRE = ["Please ", "Could you tell me: ", "Hi, I was wondering, ", "Quick question: ", "I need to know: "]
FILLER_POST = [" Thanks!", " Please be precise.", " Thank you.", " Just checking."]


def _rng(qid: str, family: str, seed: int) -> random.Random:
    h = hashlib.sha256(f"{seed}|{family}|{qid}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def _tokens(q: str) -> list[str]:
    return q.split(" ")


def _protected(tok: str, idx: int) -> bool:
    core = tok.strip(".,?!;:()\"'")
    if not core:
        return True
    if any(ch.isdigit() for ch in core):
        return True
    if "'" in tok or '"' in tok:
        return True
    if idx > 0 and core[0].isupper():
        return True
    return False


def typo_char(q: str, rng: random.Random, rate: float = 0.15) -> str:
    toks = _tokens(q)
    cand = [i for i, t in enumerate(toks) if not _protected(t, i) and len(t.strip(".,?!")) >= 4]
    if not cand:
        return q
    k = max(1, int(round(rate * len(toks))))
    for i in rng.sample(cand, min(k, len(cand))):
        t = toks[i]
        j = rng.randrange(1, max(2, len(t) - 1))
        op = rng.choice(["del", "dup", "swap"])
        if op == "del":
            t = t[:j] + t[j + 1:]
        elif op == "dup":
            t = t[:j] + t[j] + t[j:]
        elif j + 1 < len(t):
            t = t[:j] + t[j + 1] + t[j] + t[j + 2:]
        toks[i] = t
    return " ".join(toks)


def typo_keyboard(q: str, rng: random.Random, rate: float = 0.15) -> str:
    toks = _tokens(q)
    cand = [i for i, t in enumerate(toks) if not _protected(t, i) and len(t.strip(".,?!")) >= 4]
    if not cand:
        return q
    k = max(1, int(round(rate * len(toks))))
    for i in rng.sample(cand, min(k, len(cand))):
        t = toks[i]
        pos = [p for p, ch in enumerate(t) if ch.lower() in KEYB]
        if not pos:
            continue
        p = rng.choice(pos)
        t = t[:p] + rng.choice(KEYB[t[p].lower()]) + t[p + 1:]
        toks[i] = t
    return " ".join(toks)


def casing_punct(q: str, rng: random.Random) -> str:
    toks = _tokens(q)
    mode = rng.choice(["lower", "upper_first_word", "strip_punct", "lower_strip"])
    out = []
    for i, t in enumerate(toks):
        if _protected(t, i) and mode not in ("lower",):
            out.append(t)
            continue
        if mode in ("lower", "lower_strip"):
            t = t.lower() if not any(c.isdigit() for c in t) else t
        if mode in ("strip_punct", "lower_strip"):
            t = t.rstrip("?.!,;:")
        if mode == "upper_first_word" and i == 0:
            t = t.upper()
        out.append(t)
    return " ".join(out)


def filler(q: str, rng: random.Random) -> str:
    body = q[0].lower() + q[1:] if q and q[0].isupper() and not (len(q) > 1 and q[1].isupper()) else q
    pre = rng.choice(FILLER_PRE)
    post = rng.choice(FILLER_POST) if rng.random() < 0.5 else ""
    return pre + body + post


def synonym(q: str, rng: random.Random, use_wordnet: bool = False) -> str:
    toks = _tokens(q)
    changed = False
    for i, t in enumerate(toks):
        if _protected(t, i):
            continue
        core = re.sub(r"[^\w]", "", t).lower()
        if core in SYN and rng.random() < 0.8:
            rep = SYN[core]
            trail = t[len(t.rstrip(".,?!;:")):]
            if t[:1].isupper():
                rep = rep.capitalize()
            toks[i] = rep + trail
            changed = True
    if not changed and use_wordnet:
        try:  # optional
            from nltk.corpus import wordnet as wn
            for i, t in enumerate(toks):
                core = re.sub(r"[^\w]", "", t).lower()
                if _protected(t, i) or core in STOP or len(core) < 4:
                    continue
                lem = [l.name().replace("_", " ") for s in wn.synsets(core) for l in s.lemmas()
                       if l.name().lower() != core]
                if lem:
                    toks[i] = rng.choice(lem)
                    break
        except Exception:
            pass
    return " ".join(toks)


def paraphrase_rule(q: str, rng: random.Random) -> str:
    for pat, rep in PARAPHRASE_RULES:
        if pat.search(q):
            return pat.sub(rep, q, count=1)
    return q


def word_swap(q: str, rng: random.Random, n: int = 1) -> str:
    toks = _tokens(q)
    cand = [i for i in range(len(toks) - 1)
            if not _protected(toks[i], i) and not _protected(toks[i + 1], i + 1)
            and toks[i].lower().strip(".,?!") not in STOP and toks[i + 1].lower().strip(".,?!") not in STOP
            and toks[i][-1] not in ".,?!;:"]
    if not cand:
        return q
    for i in rng.sample(cand, min(n, len(cand))):
        toks[i], toks[i + 1] = toks[i + 1], toks[i]
    return " ".join(toks)


_FUNCS: dict[str, Callable] = {
    "typo_char": typo_char, "typo_keyboard": typo_keyboard, "casing_punct": casing_punct,
    "filler": filler, "synonym": synonym, "paraphrase_rule": paraphrase_rule, "word_swap": word_swap,
}


def perturb_question(question: str, qid: str, family: str, seed: int = 0) -> str:
    if family not in _FUNCS:
        raise KeyError(f"unknown family {family}; choose from {FAMILIES}")
    return _FUNCS[family](question, _rng(qid, family, seed))


def perturb_examples(exs: list[Example], family: str, seed: int = 0, keep_unchanged: bool = False) -> list[Example]:
    """Return perturbed copies (same gold, new qid ``<qid>::<family>``). Unchanged questions are dropped
    by default so a family only reports on questions it actually modified."""
    out = []
    for e in exs:
        q2 = perturb_question(e.question, e.qid, family, seed)
        if q2 == e.question and not keep_unchanged:
            continue
        out.append(Example(qid=f"{e.qid}::{family}", base_qid=e.base_qid, db_id=e.db_id, question=q2,
                           family=family, gold_sql=e.gold_sql))
    return out


def audit_sample(exs_clean: list[Example], exs_pert: list[Example], n: int = 100, seed: int = 0):
    """Rows for manual meaning-preservation audit: (qid, clean, perturbed, label_placeholder)."""
    by = {e.base_qid: e for e in exs_clean}
    rng = random.Random(seed)
    pool = list(exs_pert)
    rng.shuffle(pool)
    return [{"qid": p.qid, "family": p.family, "clean": by[p.base_qid].question, "perturbed": p.question,
             "meaning_preserved(y/n)": ""} for p in pool[:n] if p.base_qid in by]
