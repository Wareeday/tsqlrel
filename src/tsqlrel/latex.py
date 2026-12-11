"""Minimal CSV -> LaTeX (booktabs) conversion without extra dependencies."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _fmt(v):
    if isinstance(v, float):
        return "--" if pd.isna(v) else f"{v:.3f}"
    return str(v).replace("_", r"\_")


def df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = " ".join(["l"] + ["r"] * (len(df.columns) - 1))
    head = " & ".join(c.replace("_", r"\_") for c in df.columns) + r" \\"
    body = "\n".join(" & ".join(_fmt(v) for v in row) + r" \\" for row in df.itertuples(index=False))
    return (f"\\begin{{table}}[t]\n\\centering\\small\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def export_all(results_dir: str | Path, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    written = []
    for csv in sorted(Path(results_dir).glob("table_*.csv")):
        df = pd.read_csv(csv)
        keep = [c for c in df.columns if not c.endswith("_lo") and not c.endswith("_hi")] if len(df.columns) > 9 else list(df.columns)
        p = out / (csv.stem + ".tex")
        p.write_text(df_to_latex(df[keep], csv.stem.replace("_", " "), "tab:" + csv.stem), encoding="utf-8")
        written.append(p)
    return written
