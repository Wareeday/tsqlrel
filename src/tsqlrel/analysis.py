"""All tables and figures of the study, computed from the feature table.

Outputs (CSV) map to the research questions:
  table_per_family.csv       accuracy + signal quality per family (clean_fit predictor) with cluster-bootstrap CIs
  table_delta_vs_clean.csv   paired accuracy / AUROC change vs clean, bootstrap p, Holm-adjusted p
  table_decomposition.csv    RQ1: does calibration break because of base-rate shift or discrimination loss?
  table_transfer.csv         RQ3: clean_fit vs mixed_loo vs family_fit (Brier, ECE, AUROC, selective acc)
  table_ablation.csv         RQ2: leave-one-signal-group-out and single-group
  table_baselines.csv        single-signal baselines (agreement, logprob, exec_ok)
  table_efficiency.csv       cost per question
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibrate import oof_predictions
from .metrics import (aurc, auprc, auroc, bootstrap_p_two_sided, brier, cluster_bootstrap, coverage_at_target_accuracy,
                      ece, holm, prior_shift_em, prior_shift_oracle, reliability_bins, risk_coverage_curve,
                      selective_accuracy_at_coverage)
from .signals import ALL_FEATURES, GROUPS

COV = 0.8


def _ci(groups, fn, n_boot, seed):
    p, lo, hi, s = cluster_bootstrap(groups, fn, n_boot=n_boot, seed=seed)
    return p, lo, hi, s


def _fam_order(df):
    fams = [f for f in df["family"].unique() if f != "clean"]
    return ["clean"] + sorted(fams)


def prepare_table(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, dict]:
    n_total = len(df)
    d = df[df[label_col] >= 0].copy()
    d["label"] = d[label_col].astype(int)
    info = {"n_total": n_total, "n_unjudged": int(n_total - len(d))}
    return d.reset_index(drop=True), info


def per_family_table(d: pd.DataFrame, pred: np.ndarray, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for f in _fam_order(d):
        m = (d["family"] == f).to_numpy()
        y, p, g = d["label"].to_numpy()[m], pred[m], d["db_id"].to_numpy()[m]
        ok = ~np.isnan(p)
        y, p, g = y[ok], p[ok], g[ok]
        if len(y) == 0:
            continue
        def stat(fn):
            return lambda idx: fn(y[idx], p[idx])
        r = {"family": f, "n": len(y), "n_db": len(np.unique(g))}
        for name, fn in [("accuracy", lambda a, b: float(np.mean(a))), ("auroc", auroc), ("brier", brier),
                         ("ece", ece), ("sel_acc_at_80", lambda a, b: selective_accuracy_at_coverage(a, b, COV))]:
            pt, lo, hi, _ = _ci(g, stat(fn), n_boot, seed)
            r[name], r[name + "_lo"], r[name + "_hi"] = pt, lo, hi
        r["auprc"] = auprc(y, p)
        r["aurc"] = aurc(y, p)
        r["cov_at_90acc"] = coverage_at_target_accuracy(y, p, 0.90)
        feat = d.loc[m].iloc[np.where(ok)[0]]
        wrong = feat["label"].to_numpy() == 0
        conf = ((feat["agree_result"] >= 0.999) & (feat["exec_ok"] == 1)).to_numpy()
        r["confident_error_share"] = float((wrong & conf).sum() / max(1, wrong.sum()))
        rows.append(r)
    return pd.DataFrame(rows)


def delta_vs_clean(d: pd.DataFrame, pred: np.ndarray, n_boot: int, seed: int) -> pd.DataFrame:
    """Paired on base_qid; the same database clusters are resampled for clean and perturbed together."""
    d = d.assign(pred=pred)
    cl = d[d.family == "clean"].set_index("base_qid")
    rows, pvals_acc, pvals_auc = [], [], []
    for f in _fam_order(d)[1:]:
        pf = d[d.family == f].set_index("base_qid")
        common = pf.index.intersection(cl.index)
        if len(common) < 5:
            continue
        a, b = cl.loc[common], pf.loc[common]
        a = a[~a["pred"].isna()]; b = b.loc[a.index]; b = b[~b["pred"].isna()]; a = a.loc[b.index]
        ya, pa, yb, pb = a["label"].to_numpy(), a["pred"].to_numpy(), b["label"].to_numpy(), b["pred"].to_numpy()
        g = a["db_id"].to_numpy()
        dacc = lambda idx: float(np.mean(yb[idx]) - np.mean(ya[idx]))
        dauc = lambda idx: auroc(yb[idx], pb[idx]) - auroc(ya[idx], pa[idx])
        ap, alo, ahi, asamp = _ci(g, dacc, n_boot, seed)
        up, ulo, uhi, usamp = _ci(g, dauc, n_boot, seed + 1)
        pvals_acc.append(bootstrap_p_two_sided(asamp)); pvals_auc.append(bootstrap_p_two_sided(usamp))
        rows.append({"family": f, "n_pairs": len(a), "acc_clean": float(ya.mean()), "acc_family": float(yb.mean()),
                     "delta_acc": ap, "delta_acc_lo": alo, "delta_acc_hi": ahi,
                     "delta_auroc": up, "delta_auroc_lo": ulo, "delta_auroc_hi": uhi})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_acc_holm"] = holm(pvals_acc)
        out["p_auroc_holm"] = holm(pvals_auc)
    return out


def decomposition(d: pd.DataFrame, pred: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """RQ1. clean_fit probabilities are corrected for the base-rate change (oracle: uses target labels,
    diagnostic only; EM: label-free). If ECE/Brier collapse after correction while AUROC is unchanged,
    the failure is a prevalence shift, not a loss of discrimination."""
    d = d.assign(pred=pred)
    src = float(d[d.family == "clean"]["label"].mean())
    src = min(max(src, 1e-3), 1 - 1e-3)
    rows = []
    for f in _fam_order(d)[1:]:
        s = d[(d.family == f) & ~d.pred.isna()]
        if len(s) < 5:
            continue
        y, p = s["label"].to_numpy(), s["pred"].to_numpy()
        tgt = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
        p_or = prior_shift_oracle(p, src, tgt)
        p_em, est = prior_shift_em(p, src)
        e0, eo, ee = ece(y, p, n_bins), ece(y, p_or, n_bins), ece(y, p_em, n_bins)
        b0, bo, be = brier(y, p), brier(y, p_or), brier(y, p_em)
        cl = d[(d.family == "clean") & ~d.pred.isna()]
        rows.append({"family": f, "clean_rate": src, "family_rate": float(y.mean()), "em_estimated_rate": est,
                     "auroc_clean": auroc(cl["label"], cl["pred"]), "auroc_family": auroc(y, p),
                     "ece_raw": e0, "ece_oracle": eo, "ece_em": ee, "brier_raw": b0, "brier_oracle": bo, "brier_em": be,
                     "share_ece_removed_oracle": (e0 - eo) / e0 if e0 > 1e-9 else np.nan,
                     "share_ece_removed_em": (e0 - ee) / e0 if e0 > 1e-9 else np.nan})
    return pd.DataFrame(rows)


def transfer_table(d: pd.DataFrame, features: list[str], kind: str, seed: int, n_splits: int) -> tuple[pd.DataFrame, dict]:
    rows, preds = [], {}
    for proto in ["clean_fit", "mixed_loo", "family_fit"]:
        pr = oof_predictions(d, features, proto, kind, n_splits, seed)
        preds[proto] = pr
        for f in _fam_order(d):
            m = (d.family == f).to_numpy() & ~np.isnan(pr)
            if m.sum() == 0:
                continue
            y, p = d["label"].to_numpy()[m], pr[m]
            rows.append({"protocol": proto, "family": f, "n": int(m.sum()), "auroc": auroc(y, p), "brier": brier(y, p),
                         "ece": ece(y, p), "sel_acc_at_80": selective_accuracy_at_coverage(y, p, COV)})
    return pd.DataFrame(rows), preds


def ablation_table(d: pd.DataFrame, kind: str, seed: int, n_splits: int) -> pd.DataFrame:
    full = oof_predictions(d, ALL_FEATURES, "clean_fit", kind, n_splits, seed)
    pert = ((d.family != "clean").to_numpy()) & ~np.isnan(full)
    y = d["label"].to_numpy()
    base_auc, base_brier = auroc(y[pert], full[pert]), brier(y[pert], full[pert])
    rows = [{"setting": "all_signals", "group": "-", "auroc_perturbed": base_auc, "brier_perturbed": base_brier,
             "d_auroc": 0.0, "d_brier": 0.0}]
    for g, cols in GROUPS.items():
        feats = [c for c in ALL_FEATURES if c not in cols]
        pr = oof_predictions(d, feats, "clean_fit", kind, n_splits, seed)
        m = ((d.family != "clean").to_numpy()) & ~np.isnan(pr)
        a, b = auroc(y[m], pr[m]), brier(y[m], pr[m])
        rows.append({"setting": "leave_out", "group": g, "auroc_perturbed": a, "brier_perturbed": b,
                     "d_auroc": a - base_auc, "d_brier": b - base_brier})
        pr = oof_predictions(d, cols, "clean_fit", kind, n_splits, seed)
        m = ((d.family != "clean").to_numpy()) & ~np.isnan(pr)
        a, b = auroc(y[m], pr[m]), brier(y[m], pr[m])
        rows.append({"setting": "only", "group": g, "auroc_perturbed": a, "brier_perturbed": b,
                     "d_auroc": a - base_auc, "d_brier": b - base_brier})
    return pd.DataFrame(rows)


def baselines_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in _fam_order(d):
        s = d[d.family == f]
        y = s["label"].to_numpy()
        for name, col in [("agree_result", "agree_result"), ("agree_sql", "agree_sql"), ("logprob_mean", "logprob_mean"),
                          ("exec_ok", "exec_ok"), ("neg_exec_entropy", "exec_entropy")]:
            sc = -s[col].to_numpy() if name == "neg_exec_entropy" else s[col].to_numpy()
            rows.append({"family": f, "signal": name, "auroc": auroc(y, sc),
                         "sel_acc_at_80": selective_accuracy_at_coverage(y, sc, COV)})
    return pd.DataFrame(rows)


def efficiency_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("family").agg(n=("qid", "count"), sec_per_q=("seconds", "mean"), seq_per_q=("n_sequences", "mean"),
                                 tokens_per_q=("n_tokens", "mean"), calls_per_q=("n_calls", "mean")).reset_index()
    return g


# ------------------------- plots -------------------------
def _banner(ax, synthetic):
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC", transform=ax.transAxes, fontsize=34, color="red", alpha=0.18,
                ha="center", va="center", rotation=25)


def make_plots(d, per_fam, delta, pred, outdir: Path, synthetic: bool):
    outdir.mkdir(parents=True, exist_ok=True)
    fams = list(per_fam["family"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, col, ttl in [(ax[0], "accuracy", "Execution accuracy"), (ax[1], "auroc", "AUROC of reliability score")]:
        v = per_fam[col].to_numpy(); lo = per_fam[col + "_lo"].to_numpy(); hi = per_fam[col + "_hi"].to_numpy()
        a.bar(range(len(fams)), v, yerr=[v - lo, hi - v], capsize=3, color="#4c78a8")
        a.set_xticks(range(len(fams))); a.set_xticklabels(fams, rotation=40, ha="right"); a.set_title(ttl)
        a.set_ylim(0, 1); _banner(a, synthetic)
    fig.tight_layout(); fig.savefig(outdir / "fig_accuracy_auroc_per_family.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for f in ["clean"] + [x for x in fams if x != "clean"][:3]:
        m = ((d.family == f).to_numpy()) & ~np.isnan(pred)
        if m.sum() < 20:
            continue
        bins = reliability_bins(d["label"].to_numpy()[m], pred[m], 10)
        ax.plot([b[0] for b in bins], [b[1] for b in bins], "o-", label=f)
    ax.set_xlabel("predicted P(correct)"); ax.set_ylabel("observed accuracy"); ax.legend(); ax.set_title("Reliability (clean-fit)")
    _banner(ax, synthetic); fig.tight_layout(); fig.savefig(outdir / "fig_reliability.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for f in fams:
        m = ((d.family == f).to_numpy()) & ~np.isnan(pred)
        if m.sum() < 20:
            continue
        rc = risk_coverage_curve(d["label"].to_numpy()[m], pred[m])
        ax.plot([c for c, _ in rc], [r for _, r in rc], label=f, lw=2 if f == "clean" else 1)
    ax.set_xlabel("coverage"); ax.set_ylabel("risk (1 - selective accuracy)"); ax.legend(fontsize=7); ax.set_title("Risk-coverage")
    _banner(ax, synthetic); fig.tight_layout(); fig.savefig(outdir / "fig_risk_coverage.png", dpi=160); plt.close(fig)

    if len(delta):
        fig, ax = plt.subplots(figsize=(6, 4))
        v = delta["delta_auroc"].to_numpy(); lo = delta["delta_auroc_lo"].to_numpy(); hi = delta["delta_auroc_hi"].to_numpy()
        ax.bar(range(len(delta)), v, yerr=[v - lo, hi - v], capsize=3, color="#f58518")
        ax.axhline(0, color="k", lw=1); ax.set_xticks(range(len(delta))); ax.set_xticklabels(delta["family"], rotation=40, ha="right")
        ax.set_title("AUROC change vs clean (paired)"); _banner(ax, synthetic)
        fig.tight_layout(); fig.savefig(outdir / "fig_delta_auroc.png", dpi=160); plt.close(fig)


# ------------------------- manifest -------------------------
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(outdir: Path, cfg: dict, extra_files: list[Path], info: dict) -> None:
    import numpy, pandas, sklearn, scipy
    commit = "unknown"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        pass
    man = {"python": sys.version, "platform": platform.platform(),
           "packages": {"numpy": numpy.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__,
                        "scipy": scipy.__version__},
           "git_commit": commit, "config": cfg, "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
           "info": info, "files": {str(p.name): _sha(p) for p in extra_files if p.exists()}}
    (outdir / "manifest.json").write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")


def run_analysis(df: pd.DataFrame, cfg: dict, outdir: Path, synthetic: bool = False) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    label_col = cfg.get("label_col", "label_exec")
    d, info = prepare_table(df, label_col)
    kind, seed = cfg.get("predictor", "logreg"), cfg.get("seed", 0)
    n_boot, n_splits = cfg.get("n_boot", 1000), cfg.get("n_splits", 5)
    if "clean" not in set(d.family):
        raise ValueError("table has no 'clean' rows")
    protos_tbl, preds = transfer_table(d, ALL_FEATURES, kind, seed, n_splits)
    pred = preds["clean_fit"]
    per_fam = per_family_table(d, pred, n_boot, seed)
    delta = delta_vs_clean(d, pred, n_boot, seed)
    decomp = decomposition(d, pred)
    abl = ablation_table(d, kind, seed, n_splits)
    base = baselines_table(d)
    eff = efficiency_table(df)
    files = {"table_per_family.csv": per_fam, "table_delta_vs_clean.csv": delta, "table_decomposition.csv": decomp,
             "table_transfer.csv": protos_tbl, "table_ablation.csv": abl, "table_baselines.csv": base,
             "table_efficiency.csv": eff}
    for name, t in files.items():
        t.to_csv(outdir / name, index=False)
    make_plots(d, per_fam, delta, pred, outdir, synthetic)
    info.update({"label_col": label_col, "synthetic": synthetic, "predictor": kind, "n_databases": int(d.db_id.nunique())})
    write_manifest(outdir, cfg, [outdir / n for n in files], info)
    if synthetic:
        (outdir / "SYNTHETIC_README.txt").write_text("All numbers in this folder come from a FAKE model on toy data. "
                                                       "They are not research results.\n")
    return {"tables": files, "info": info}
