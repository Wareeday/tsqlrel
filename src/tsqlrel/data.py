"""Dataset loading, schema serialisation and the gold-SQL barrier.

Design rule: gold SQL lives ONLY in the label store (``labels.jsonl``).
Prompt files never contain it, and the generation step only ever reads prompt files.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Example:
    qid: str            # unique id of the (possibly perturbed) question
    base_qid: str       # id of the clean question it derives from
    db_id: str
    question: str
    family: str = "clean"   # perturbation family ("clean" for unperturbed)
    gold_sql: str | None = None   # NEVER written to prompt files


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str | Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def db_path(db_root: str | Path, db_id: str) -> Path:
    """Spider layout: <db_root>/<db_id>/<db_id>.sqlite"""
    return Path(db_root) / db_id / f"{db_id}.sqlite"


def load_spider_split(spider_dir: str | Path, split: str = "dev", limit: int | None = None) -> list[Example]:
    """Load Spider ``dev.json`` / ``train_spider.json``. Requires fields question, query, db_id."""
    p = Path(spider_dir) / f"{split}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Download Spider from https://yale-lily.github.io/spider")
    items = json.loads(p.read_text(encoding="utf-8"))
    exs = []
    for i, it in enumerate(items):
        exs.append(Example(qid=f"{split}-{i:05d}", base_qid=f"{split}-{i:05d}", db_id=it["db_id"],
                           question=it["question"].strip(), gold_sql=it["query"].strip()))
        if limit and len(exs) >= limit:
            break
    return exs


def load_generic_json(path: str | Path, family: str, prefix: str = "x", limit: int | None = None) -> list[Example]:
    """Adapter for Dr.Spider-style files: a JSON list with question/query/db_id.
    The exact Dr.Spider layout MUST be verified locally; adapt the path, not this function."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    exs = []
    for i, it in enumerate(items):
        qid = f"{prefix}-{i:05d}"
        exs.append(Example(qid=qid, base_qid=it.get("base_qid", qid), db_id=it["db_id"],
                           question=it["question"].strip(), family=family, gold_sql=it.get("query")))
        if limit and len(exs) >= limit:
            break
    return exs


def schema_text(db_file: str | Path, sample_rows: int = 0) -> str:
    """Serialise the schema as the original CREATE statements (+ optional sample rows)."""
    con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name")
        parts = []
        for name, sql in cur.fetchall():
            if name.startswith("sqlite_"):
                continue
            parts.append(sql.strip() + ";")
            if sample_rows > 0:
                try:
                    rows = con.execute(f'SELECT * FROM "{name}" LIMIT {int(sample_rows)}').fetchall()
                    for r in rows:
                        parts.append("-- " + " | ".join(str(v)[:30] for v in r))
                except sqlite3.Error:
                    pass
        return "\n".join(parts)
    finally:
        con.close()


def schema_identifiers(db_file: str | Path) -> tuple[set[str], set[str]]:
    """Return (table names, column names), lower-cased, read from the database."""
    con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        tables, cols = set(), set()
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            if t.startswith("sqlite_"):
                continue
            tables.add(t.lower())
            for r in con.execute(f'PRAGMA table_info("{t}")'):
                cols.add(r[1].lower())
        return tables, cols
    finally:
        con.close()


def examples_to_label_rows(exs: Iterable[Example]) -> list[dict]:
    return [{"qid": e.qid, "base_qid": e.base_qid, "db_id": e.db_id, "family": e.family,
             "question": e.question, "gold_sql": e.gold_sql} for e in exs]


def examples_to_prompt_rows(exs: Iterable[Example], db_root: str | Path, prompt_builder, sample_rows: int = 0) -> list[dict]:
    """Prompt rows deliberately exclude gold_sql."""
    cache: dict[str, str] = {}
    rows = []
    for e in exs:
        if e.db_id not in cache:
            cache[e.db_id] = schema_text(db_path(db_root, e.db_id), sample_rows)
        rows.append({"qid": e.qid, "db_id": e.db_id, "family": e.family,
                     "question": e.question, "prompt": prompt_builder(cache[e.db_id], e.question)})
    return rows


def assert_no_gold_in_prompts(prompt_rows: list[dict], label_rows: list[dict]) -> None:
    """Hard barrier test: no gold SQL string may appear inside any prompt."""
    gold = {r["qid"]: (r.get("gold_sql") or "").strip() for r in label_rows}
    for p in prompt_rows:
        g = gold.get(p["qid"], "")
        if g and g in p["prompt"]:
            raise AssertionError(f"Gold SQL leaked into prompt for {p['qid']}")
        if "gold_sql" in p:
            raise AssertionError("gold_sql key present in prompt row")
