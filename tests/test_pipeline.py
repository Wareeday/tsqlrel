import inspect, tempfile, json
from pathlib import Path
import numpy as np, pandas as pd
from tsqlrel import signals
from tsqlrel.calibrate import oof_predictions
from tsqlrel.data import assert_no_gold_in_prompts, read_jsonl
from tsqlrel.generate import extract_sql, run_generation
from tsqlrel.pipeline import prepare, generate, build_table, run_dir
from tsqlrel.synthetic import make_synthetic_spider, MockBackend
from tsqlrel.perturb import FAMILIES


def _cfg(tmp, n_dbs=6, n_q=12):
    sp = make_synthetic_spider(Path(tmp) / "sp", n_dbs, n_q, 0)
    return {"spider_dir": str(sp), "out_dir": tmp, "run_name": "r", "families": FAMILIES[:3], "n_samples": 3,
            "seed": 0, "n_boot": 30, "n_splits": 3}


def test_gold_barrier_in_prepare_and_detects_leak():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp); prepare(cfg)
        rd = run_dir(cfg); labels = read_jsonl(rd / "labels.jsonl")
        for pf in (rd / "prompts").glob("*.jsonl"):
            rows = read_jsonl(pf)
            assert_no_gold_in_prompts(rows, labels)
            assert all("gold_sql" not in r and "query" not in r for r in rows)
        bad = [{"qid": labels[0]["qid"], "prompt": "x " + labels[0]["gold_sql"]}]
        try:
            assert_no_gold_in_prompts(bad, labels); raise SystemError("leak not detected")
        except AssertionError:
            pass


def test_signals_api_has_no_gold_parameter():
    params = inspect.signature(signals.compute_signals).parameters
    assert not any("gold" in p for p in params)


def test_extract_sql():
    assert extract_sql("Sure:\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("SELECT a\nFROM t;") == "SELECT a FROM t"


def test_generation_resumes():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp); prepare(cfg); rd = run_dir(cfg)
        labels = {r["qid"]: r["gold_sql"] for r in read_jsonl(rd / "labels.jsonl")}
        be = MockBackend(labels)
        pf = rd / "prompts" / "clean.jsonl"; out = rd / "g.jsonl"
        assert run_generation(pf, out, be, 2, limit=5) == 5
        assert run_generation(pf, out, be, 2, limit=5) == 0           # nothing redone
        assert run_generation(pf, out, be, 2) == len(read_jsonl(pf)) - 5
        assert len({r["qid"] for r in read_jsonl(out)}) == len(read_jsonl(pf))


def test_table_labels_and_perfect_model():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp); prepare(cfg); rd = run_dir(cfg)
        labels = {r["qid"]: r["gold_sql"] for r in read_jsonl(rd / "labels.jsonl")}
        class Perfect(MockBackend):
            def generate_one(self, prompt, n, qid):
                from tsqlrel.generate import GenOutput
                g = self.gold[qid.split("::")[0]]
                return GenOutput(g, -0.1, -0.2, [g] * n, 10, 0.1)
        generate(cfg, Perfect(labels), "p")
        df = build_table(cfg, "p")
        assert (df.label_exec == 1).all()                          # gold == pred -> always correct
        assert (df.agree_result == 1).all() and (df.exec_ok == 1).all()


def test_database_disjoint_predictions_cannot_memorise_db():
    rng = np.random.default_rng(0)
    rows = []
    for d in range(12):
        rate = 0.9 if d % 2 == 0 else 0.1                          # label depends only on the database
        for _ in range(60):
            rows.append({"db_id": f"d{d}", "family": "clean", "label": int(rng.random() < rate), "dbnum": float(d),
                         "noise": rng.normal()})
    df = pd.DataFrame(rows)
    pred = oof_predictions(df, ["dbnum", "noise"], "clean_fit", "rf", n_splits=4)
    from tsqlrel.metrics import auroc
    assert auroc(df.label.to_numpy(), pred) < 0.75                  # row-wise CV would give ~0.95
