"""Run layout, preparation (prompts+labels), generation driver and feature-table builder.

runs/<name>/
  labels.jsonl                  gold SQL lives ONLY here
  prompts/<set>.jsonl           gold-free prompts
  generations/<model_tag>/<set>.jsonl
  table_<model_tag>.csv         features + labels (built by `build-table`)
  results_<model_tag>/          tables, plots, manifest
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .data import (Example, assert_no_gold_in_prompts, db_path, examples_to_label_rows, examples_to_prompt_rows,
                   load_generic_json, load_spider_split, read_jsonl, schema_identifiers, write_jsonl)
from .executor import execute_sql, results_match
from .generate import run_generation
from .perturb import perturb_examples
from .prompts import build_prompt
from .signals import compute_signals


def model_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def run_dir(cfg: dict) -> Path:
    return Path(cfg["out_dir"]) / cfg["run_name"]


def prepare(cfg: dict) -> dict:
    """Create clean + perturbed example sets, labels.jsonl and prompt files. Returns {set_name: n}."""
    rd = run_dir(cfg)
    clean = load_spider_split(cfg["spider_dir"], cfg.get("split", "dev"), cfg.get("limit"))
    db_root = cfg.get("db_root") or str(Path(cfg["spider_dir"]) / "database")
    sets: dict[str, list[Example]] = {"clean": clean}
    for fam in cfg.get("families", []):
        sets[fam] = perturb_examples(clean, fam, seed=cfg.get("perturb_seed", 0))
    for item in cfg.get("external_sets", []) or []:   # e.g. Dr.Spider question sets (layout must be verified!)
        sets[item["name"]] = load_generic_json(item["path"], family=item["name"], prefix=item["name"],
                                               limit=cfg.get("limit"))
    all_ex = [e for v in sets.values() for e in v]
    labels = examples_to_label_rows(all_ex)
    write_jsonl(rd / "labels.jsonl", labels)
    counts = {}
    for name, exs in sets.items():
        rows = examples_to_prompt_rows(exs, db_root, build_prompt, cfg.get("sample_rows", 0))
        assert_no_gold_in_prompts(rows, labels)
        counts[name] = write_jsonl(rd / "prompts" / f"{name}.jsonl", rows)
    return counts


def generate(cfg: dict, backend, tag: str, sets: list[str] | None = None, limit: int | None = None) -> dict:
    rd = run_dir(cfg)
    out = {}
    for pf in sorted((rd / "prompts").glob("*.jsonl")):
        if sets and pf.stem not in sets:
            continue
        out[pf.stem] = run_generation(pf, rd / "generations" / tag / f"{pf.stem}.jsonl", backend,
                                      n_samples=cfg.get("n_samples", 5), limit=limit)
    return out


def build_table(cfg: dict, tag: str, use_testsuite: bool = False) -> pd.DataFrame:
    """Join generations with labels, compute gold-free features and the execution-match label."""
    rd = run_dir(cfg)
    db_root = cfg.get("db_root") or str(Path(cfg["spider_dir"]) / "database")
    labels = {r["qid"]: r for r in read_jsonl(rd / "labels.jsonl")}
    ident_cache, gold_cache, rows = {}, {}, []
    ts = None
    if use_testsuite and cfg.get("test_suite_root"):
        from .testsuite import TestSuiteJudge
        ts = TestSuiteJudge(cfg["test_suite_root"], cfg.get("test_suite_repo"))
    for gf in sorted((rd / "generations" / tag).glob("*.jsonl")):
        for g in read_jsonl(gf):
            lab = labels[g["qid"]]
            dbf = db_path(db_root, g["db_id"])
            if g["db_id"] not in ident_cache:
                ident_cache[g["db_id"]] = schema_identifiers(dbf)
            tables, cols = ident_cache[g["db_id"]]
            feats, pres = compute_signals(g["question"], g["greedy_sql"], g.get("samples", []), dbf,
                                          g.get("logprob_mean"), g.get("logprob_min"), tables, cols)
            gold_sql = lab["gold_sql"]
            if gold_sql in gold_cache.setdefault(g["db_id"], {}):
                gres = gold_cache[g["db_id"]][gold_sql]
            else:
                gres = execute_sql(dbf, gold_sql, timeout_s=30)
                gold_cache[g["db_id"]][gold_sql] = gres
            label_exec = int(results_match(pres, gres, gold_sql)) if gres.ok else -1  # -1 = unjudged
            row = {"qid": g["qid"], "base_qid": lab["base_qid"], "db_id": g["db_id"], "family": lab["family"],
                   "label_exec": label_exec, "seconds": g.get("seconds", 0.0), "n_sequences": g.get("n_sequences", 1),
                   "n_tokens": g.get("n_tokens", 0), "n_calls": g.get("n_calls", 1), **feats}
            if ts is not None:
                row["label_ts"] = ts.judge(g["db_id"], g["greedy_sql"], gold_sql)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(rd / f"table_{tag}.csv", index=False)
    return df
