"""Command line interface:  tsqlrel <command> [options]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml


def load_cfg(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("out_dir", "runs")
    cfg.setdefault("run_name", "run1")
    return cfg


def cmd_check_data(a):
    from .data import load_spider_split, db_path
    from .executor import execute_sql
    exs = load_spider_split(a.spider_dir, a.split)
    dbs = sorted({e.db_id for e in exs})
    root = Path(a.spider_dir) / "database"
    missing = [d for d in dbs if not db_path(root, d).exists()]
    bad = 0
    for e in exs:
        if e.db_id in missing:
            continue
        if not execute_sql(db_path(root, e.db_id), e.gold_sql, 30).ok:
            bad += 1
    print(f"questions={len(exs)} databases={len(dbs)} missing_db_files={len(missing)} gold_not_executing={bad}")
    print("OK" if not missing and bad == 0 else "PROBLEM: fix data before continuing (expected dev: 1034 questions, 20 databases)")
    return 0 if not missing else 1


def cmd_prepare(a):
    from .pipeline import prepare
    counts = prepare(load_cfg(a.config))
    print(json.dumps(counts, indent=1))


def _backend(cfg: dict, name: str | None):
    m = cfg.get("model", {})
    name = name or m.get("backend", "hf")
    if name == "hf":
        from .generate import HFBackend
        return HFBackend(m["name"], m.get("revision"), m.get("dtype", "float16"), m.get("max_new_tokens", 256),
                         m.get("temperature", 0.7), m.get("top_p", 0.95), m.get("load_in_4bit", False), cfg.get("seed", 0))
    raise SystemExit("use `tsqlrel synthetic` for the mock backend")


def cmd_generate(a):
    from .pipeline import generate, model_tag
    cfg = load_cfg(a.config)
    be = _backend(cfg, a.backend)
    tag = model_tag(cfg["model"]["name"])
    print(f"model={be.name} resolved_revision={getattr(be, 'resolved_revision', '?')}  (record this hash!)")
    print(generate(cfg, be, tag, a.sets, a.limit))


def cmd_build_table(a):
    from .pipeline import build_table, model_tag
    cfg = load_cfg(a.config)
    df = build_table(cfg, model_tag(cfg["model"]["name"]), use_testsuite=a.testsuite)
    print(df.groupby("family").agg(n=("qid", "count"), acc=("label_exec", lambda s: (s[s >= 0] == 1).mean()),
                                   unjudged=("label_exec", lambda s: int((s < 0).sum()))))


def cmd_analyze(a):
    from .analysis import run_analysis
    from .pipeline import model_tag, run_dir
    cfg = load_cfg(a.config)
    tag = model_tag(cfg["model"]["name"])
    df = pd.read_csv(run_dir(cfg) / f"table_{tag}.csv")
    out = run_dir(cfg) / f"results_{tag}"
    res = run_analysis(df, cfg, out, synthetic=False)
    print("written to", out, res["info"])


def cmd_latex(a):
    from .latex import export_all
    for p in export_all(a.results, a.out):
        print(p)


def cmd_audit(a):
    from .data import load_spider_split
    from .perturb import audit_sample, perturb_examples
    cfg = load_cfg(a.config)
    clean = load_spider_split(cfg["spider_dir"], cfg.get("split", "dev"), cfg.get("limit"))
    for fam in a.families:
        rows = audit_sample(clean, perturb_examples(clean, fam, cfg.get("perturb_seed", 0)), a.n)
        p = Path(cfg["out_dir"]) / cfg["run_name"] / f"audit_{fam}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(p, index=False)
        print("fill the last column by hand:", p)


def cmd_synthetic(a):
    from .synthetic import run_synthetic
    run_synthetic(a.out, n_dbs=a.n_dbs, n_q=a.n_q, n_boot=a.n_boot)


def cmd_selftest(a):
    from .generate import HFBackend
    from .prompts import build_prompt
    be = HFBackend(a.model, a.revision)
    schema = "CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, city TEXT);"
    qs = ["How many people are there?", "List the names of people older than 30.", "What is the average age of people?"]
    print("resolved revision:", be.resolved_revision)
    for q in qs:
        o = be.generate_one(build_prompt(schema, q), 0, "selftest")
        print(q, "->", o.greedy_sql)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tsqlrel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check-data"); s.add_argument("--spider-dir", required=True); s.add_argument("--split", default="dev"); s.set_defaults(f=cmd_check_data)
    s = sub.add_parser("prepare"); s.add_argument("--config", required=True); s.set_defaults(f=cmd_prepare)
    s = sub.add_parser("generate"); s.add_argument("--config", required=True); s.add_argument("--backend", default=None)
    s.add_argument("--sets", nargs="*"); s.add_argument("--limit", type=int); s.set_defaults(f=cmd_generate)
    s = sub.add_parser("build-table"); s.add_argument("--config", required=True); s.add_argument("--testsuite", action="store_true"); s.set_defaults(f=cmd_build_table)
    s = sub.add_parser("analyze"); s.add_argument("--config", required=True); s.set_defaults(f=cmd_analyze)
    s = sub.add_parser("latex"); s.add_argument("--results", required=True); s.add_argument("--out", required=True); s.set_defaults(f=cmd_latex)
    s = sub.add_parser("audit"); s.add_argument("--config", required=True); s.add_argument("--families", nargs="+", default=["word_swap", "synonym"])
    s.add_argument("--n", type=int, default=100); s.set_defaults(f=cmd_audit)
    s = sub.add_parser("synthetic"); s.add_argument("--out", default="runs/synthetic"); s.add_argument("--n-dbs", type=int, default=10)
    s.add_argument("--n-q", type=int, default=30); s.add_argument("--n-boot", type=int, default=200); s.set_defaults(f=cmd_synthetic)
    s = sub.add_parser("selftest"); s.add_argument("--model", required=True); s.add_argument("--revision", default=None); s.set_defaults(f=cmd_selftest)
    a = ap.parse_args(argv)
    return a.f(a) or 0


if __name__ == "__main__":
    sys.exit(main())
