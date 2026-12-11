"""SYNTHETIC data and a FAKE model, for pipeline testing only.

Nothing produced from this module is a research result. All outputs derived from it must carry the
SYNTHETIC banner. The fake model is allowed to peek at gold SQL (it simulates a model); the real
generation path (generate.py) never sees gold.
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
from pathlib import Path

from .generate import GenOutput

CITIES = ["Paris", "Lahore", "Tokyo", "Lima", "Oslo", "Cairo"]
NAMES = ["Ali", "Sara", "Omar", "Mina", "Jon", "Eva", "Raj", "Lea", "Ken", "Zoe", "Ivan", "Nora"]
FAMILY_PENALTY = {"clean": 0.0, "typo_char": 0.08, "typo_keyboard": 0.10, "casing_punct": 0.02, "filler": 0.03,
                  "synonym": 0.12, "paraphrase_rule": 0.06, "word_swap": 0.20}


def make_synthetic_spider(out_dir: str | Path, n_dbs: int = 10, n_q_per_db: int = 30, seed: int = 0) -> Path:
    out = Path(out_dir)
    (out / "database").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items = []
    for d in range(n_dbs):
        db_id = f"toy_{d:02d}"
        p = out / "database" / db_id
        p.mkdir(parents=True, exist_ok=True)
        f = p / f"{db_id}.sqlite"
        if f.exists():
            f.unlink()
        con = sqlite3.connect(f)
        con.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, city TEXT)")
        con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, person_id INTEGER, amount REAL, "
                    "FOREIGN KEY(person_id) REFERENCES people(id))")
        n = rng.randint(20, 40)
        for i in range(n):
            con.execute("INSERT INTO people VALUES (?,?,?,?)",
                        (i, rng.choice(NAMES), rng.randint(18, 80), rng.choice(CITIES)))
        for j in range(n * 2):
            con.execute("INSERT INTO orders VALUES (?,?,?)", (j, rng.randrange(n), round(rng.uniform(5, 500), 2)))
        con.commit()
        con.close()
        for _ in range(n_q_per_db):
            k = rng.randint(0, 6)
            a = rng.randint(25, 65)
            c = rng.choice(CITIES)
            amt = rng.choice([50, 100, 200, 300])
            T = [
                ("How many people are there?", "SELECT COUNT(*) FROM people"),
                (f"List the names of people older than {a}.", f"SELECT name FROM people WHERE age > {a}"),
                ("What is the average age of people?", "SELECT AVG(age) FROM people"),
                (f"Show the names of people living in {c}.", f"SELECT name FROM people WHERE city = '{c}'"),
                ("What is the total amount of all orders?", "SELECT SUM(amount) FROM orders"),
                ("Which person has the highest age?", "SELECT name FROM people ORDER BY age DESC LIMIT 1"),
                (f"List the names of people with an order above {amt}.",
                 f"SELECT DISTINCT T1.name FROM people AS T1 JOIN orders AS T2 ON T1.id = T2.person_id WHERE T2.amount > {amt}"),
            ][k]
            items.append({"db_id": db_id, "question": T[0], "query": T[1]})
    (out / "dev.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    return out


class MockBackend:
    """FAKE model. Correctness probability falls with query complexity and perturbation strength."""
    name = "mock-SYNTHETIC"

    def __init__(self, gold_by_qid: dict[str, str], seed: int = 0, base_acc: float = 0.82):
        self.gold, self.seed, self.base = gold_by_qid, seed, base_acc

    def _rng(self, qid: str, salt: str = "") -> random.Random:
        import hashlib
        return random.Random(int(hashlib.sha256(f"{self.seed}|{qid}|{salt}".encode()).hexdigest()[:12], 16))

    @staticmethod
    def _corrupt(sql: str, r: random.Random) -> str:
        kind = r.choice(["syntax", "schema", "filter", "agg", "limit"])
        if kind == "syntax":
            return sql[: max(8, len(sql) // 2)]
        if kind == "schema":
            return sql.replace("name", "full_name", 1) if "name" in sql else sql.replace("age", "years", 1)
        if kind == "filter":
            m = re.search(r"\d+", sql)
            if m:
                return sql[: m.start()] + str(int(m.group()) + 7) + sql[m.end():]
            return sql + " WHERE age > 30" if "WHERE" not in sql else sql.replace("=", "<>", 1)
        if kind == "agg":
            return sql.replace("AVG", "MAX").replace("SUM", "COUNT").replace("COUNT(*)", "COUNT(DISTINCT city)")
        return sql + " LIMIT 1" if "LIMIT" not in sql else sql.replace("LIMIT 1", "LIMIT 2")

    def generate_one(self, prompt: str, n_samples: int, qid: str) -> GenOutput:
        base_id, _, fam = qid.partition("::")
        fam = fam or "clean"
        gold = self.gold[base_id]
        r = self._rng(qid)
        hard = 0.05 * (gold.upper().count("JOIN") * 2 + gold.upper().count("ORDER"))
        p = max(0.05, self.base - FAMILY_PENALTY.get(fam, 0.1) - hard)
        correct = r.random() < p
        sql = gold if correct else self._corrupt(gold, r)
        overconf = (not correct) and r.random() < 0.15
        lp = r.gauss(-0.12 if (correct or overconf) else -0.45, 0.08 if correct else 0.15)
        samples = []
        for i in range(n_samples):
            rs = self._rng(qid, f"s{i}")
            keep = 0.85 if (correct or overconf) else 0.35
            if rs.random() < keep:
                samples.append(sql)
            else:
                samples.append(gold if rs.random() < 0.3 else self._corrupt(gold, rs))
        return GenOutput(greedy_sql=sql, greedy_logprob_mean=min(-0.01, lp), greedy_logprob_min=min(-0.02, lp - 0.3),
                         samples=samples, n_tokens=30, seconds=0.2 + 0.1 * r.random())


def run_synthetic(out: str | Path, n_dbs: int = 10, n_q: int = 30, n_boot: int = 200, seed: int = 0) -> Path:
    """End-to-end run on toy data with the FAKE model. Output folders are marked SYNTHETIC."""
    from .analysis import run_analysis
    from .data import read_jsonl
    from .pipeline import build_table, generate, prepare, run_dir
    out = Path(out)
    sp = make_synthetic_spider(out / "spider_toy", n_dbs, n_q, seed)
    from .perturb import FAMILIES
    cfg = {"spider_dir": str(sp), "split": "dev", "out_dir": str(out), "run_name": "run", "families": FAMILIES,
           "n_samples": 5, "seed": seed, "n_boot": n_boot, "n_splits": 5, "predictor": "logreg"}
    prepare(cfg)
    labels = {r["qid"]: r["gold_sql"] for r in read_jsonl(run_dir(cfg) / "labels.jsonl")}
    be = MockBackend(labels, seed)
    generate(cfg, be, "mock-SYNTHETIC")
    df = build_table(cfg, "mock-SYNTHETIC")
    res = run_analysis(df, cfg, run_dir(cfg) / "results_SYNTHETIC", synthetic=True)
    print("SYNTHETIC run finished:", run_dir(cfg) / "results_SYNTHETIC")
    return run_dir(cfg) / "results_SYNTHETIC"
