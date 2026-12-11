"""Gold-free reliability signals (usable at deployment time).

Signal groups (used for ablation):
  exec      : execution success, error type, emptiness, result size
  agree     : agreement between greedy and sampled candidates (result-level and SQL-level)
  shape     : structural complexity of the SQL
  ground    : schema grounding and question<->SQL alignment (lexical)
  logprob   : decoding log-probability of the greedy answer
  qmeta     : question length (a cheap nuisance covariate)

No function in this module accepts gold SQL or gold answers.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from .data import schema_identifiers
from .executor import ExecResult, execute_sql, result_signature, has_order_by

GROUPS = {
    "exec": ["exec_ok", "err_syntax", "err_schema", "err_other", "empty_result", "log_nrows", "single_cell"],
    "agree": ["agree_result", "agree_sql", "n_unique_results_norm", "exec_entropy", "sample_exec_rate"],
    "shape": ["n_joins", "n_agg", "has_group", "has_order", "has_subquery", "n_conditions", "sql_len_tok", "has_distinct"],
    "ground": ["frac_tables_in_q", "frac_cols_in_q", "literal_in_q", "numbers_in_q", "q_content_covered"],
    "logprob": ["logprob_mean", "logprob_min"],
    "qmeta": ["q_len_tok"],
}
ALL_FEATURES = [f for g in GROUPS.values() for f in g]

_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "with", "by",
         "at", "from", "that", "which", "what", "who", "how", "many", "each", "all", "than", "as", "me", "show",
         "list", "give", "find", "tell", "number", "please", "their", "there", "have", "has", "do", "does", "be"}
_KW = {"select", "from", "where", "group", "by", "order", "having", "limit", "join", "on", "as", "and", "or", "not",
       "in", "like", "between", "distinct", "count", "sum", "avg", "min", "max", "asc", "desc", "union", "intersect",
       "except", "is", "null", "left", "inner", "outer", "case", "when", "then", "else", "end", "with", "exists"}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", s.lower())


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def sql_shape(sql: str) -> dict:
    s = (sql or "").lower()
    toks = re.findall(r"[a-z_]+|\d+|[<>=!]+", s)
    return {
        "n_joins": len(re.findall(r"\bjoin\b", s)),
        "n_agg": len(re.findall(r"\b(count|sum|avg|min|max)\s*\(", s)),
        "has_group": int("group by" in s),
        "has_order": int(has_order_by(s)),
        "has_subquery": int(len(re.findall(r"\(\s*select\b", s)) > 0 or len(re.findall(r"\b(union|intersect|except)\b", s)) > 0),
        "n_conditions": len(re.findall(r"\b(and|or)\b", s)) + int("where" in s),
        "sql_len_tok": len(toks),
        "has_distinct": int("distinct" in s),
    }


def _literals(sql: str) -> tuple[list[str], list[str]]:
    strs = re.findall(r"'([^']*)'", sql or "") + re.findall(r'"([^"]*)"', sql or "")
    clean = re.sub(r"'[^']*'|\"[^\"]*\"", " ", sql or "")
    nums = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", clean)
    return strs, nums


def grounding_features(question: str, sql: str, tables: set[str], cols: set[str]) -> dict:
    qw = {_stem(w) for w in _words(question)}
    qtext = question.lower()
    idents = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql or "")]
    used_t = {w.lower() for w in idents if w.lower() in tables}
    used_c = {w.lower() for w in idents if w.lower() in cols and w.lower() not in _KW}

    def in_q(name: str) -> bool:
        parts = [_stem(p) for p in name.split("_") if p]
        return bool(parts) and all(p in qw for p in parts) or any(p in qw for p in parts if len(p) > 3)

    f_t = (sum(in_q(t) for t in used_t) / len(used_t)) if used_t else 0.0
    f_c = (sum(in_q(c) for c in used_c) / len(used_c)) if used_c else 0.0
    strs, nums = _literals(sql)
    lit = (sum(1 for s in strs if s.lower().strip("%") in qtext) / len(strs)) if strs else 1.0
    num = (sum(1 for n in nums if n in qtext) / len(nums)) if nums else 1.0
    content = [_stem(w) for w in _words(question) if w not in _STOP and len(w) > 2]
    sql_words = {_stem(p) for w in re.findall(r"[A-Za-z_]+", (sql or "").lower()) for p in w.split("_") if p}
    sql_words |= {w for s in strs for w in _stem_list(s)}
    cov = (sum(1 for w in content if w in sql_words) / len(content)) if content else 1.0
    return {"frac_tables_in_q": f_t, "frac_cols_in_q": f_c, "literal_in_q": lit, "numbers_in_q": num,
            "q_content_covered": cov}


def _stem_list(s: str) -> list[str]:
    return [_stem(w) for w in _words(s)]


def _norm_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", (sql or "").lower().strip().rstrip(";"))


def compute_signals(question: str, greedy_sql: str, samples: list[str], db_file: str | Path,
                    logprob_mean: float | None, logprob_min: float | None,
                    tables: set[str] | None = None, cols: set[str] | None = None,
                    timeout_s: float = 10.0) -> tuple[dict, ExecResult]:
    """Compute all gold-free features for one prediction. Also returns the greedy ExecResult."""
    if tables is None or cols is None:
        tables, cols = schema_identifiers(db_file)
    res = execute_sql(db_file, greedy_sql, timeout_s)
    f: dict = {}
    f["exec_ok"] = int(res.ok)
    f["err_syntax"] = int(res.error_type in ("syntax", "forbidden"))
    f["err_schema"] = int(res.error_type == "schema")
    f["err_other"] = int(res.error_type in ("other", "timeout"))
    n = len(res.rows) if res.ok and res.rows is not None else 0
    f["empty_result"] = int(res.ok and n == 0)
    f["log_nrows"] = math.log1p(n)
    f["single_cell"] = int(res.ok and n == 1 and len(res.rows[0]) == 1)

    ordered = has_order_by(greedy_sql)
    g_sig = result_signature(res, ordered)
    sig_list, ok_count = [], 0
    for s in samples:
        r = execute_sql(db_file, s, timeout_s)
        ok_count += int(r.ok)
        sig_list.append(result_signature(r, has_order_by(s)))
    k = len(samples)
    if k:
        f["agree_result"] = (sum(1 for s in sig_list if s is not None and g_sig is not None and s == g_sig) / k)
        f["agree_sql"] = sum(1 for s in samples if _norm_sql(s) == _norm_sql(greedy_sql)) / k
        allsigs = [g_sig] + sig_list
        cnt = Counter(("FAIL" if x is None else x) for x in allsigs)
        f["n_unique_results_norm"] = (len(cnt) - 1) / max(1, len(allsigs) - 1) if len(allsigs) > 1 else 0.0
        tot = sum(cnt.values())
        f["exec_entropy"] = -sum((c / tot) * math.log(c / tot) for c in cnt.values())
        f["sample_exec_rate"] = ok_count / k
    else:  # no samples available -> neutral, informative-free values
        f.update({"agree_result": 0.5, "agree_sql": 0.5, "n_unique_results_norm": 0.0, "exec_entropy": 0.0,
                  "sample_exec_rate": 0.5})
    f.update(sql_shape(greedy_sql))
    f.update(grounding_features(question, greedy_sql, tables, cols))
    f["logprob_mean"] = logprob_mean if logprob_mean is not None else 0.0
    f["logprob_min"] = logprob_min if logprob_min is not None else 0.0
    f["q_len_tok"] = len(question.split())
    return f, res
