import tempfile
from pathlib import Path
import pandas as pd
from tsqlrel.synthetic import run_synthetic


def test_end_to_end_synthetic_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        res = run_synthetic(tmp, n_dbs=8, n_q=20, n_boot=40)
        for name in ["table_per_family.csv", "table_delta_vs_clean.csv", "table_decomposition.csv", "table_transfer.csv",
                     "table_ablation.csv", "table_baselines.csv", "table_efficiency.csv", "manifest.json",
                     "SYNTHETIC_README.txt", "fig_reliability.png", "fig_risk_coverage.png"]:
            assert (res / name).exists(), name
        pf = pd.read_csv(res / "table_per_family.csv")
        assert pf.loc[pf.family == "word_swap", "accuracy"].iloc[0] < pf.loc[pf.family == "clean", "accuracy"].iloc[0]
        assert ((pf.auroc >= 0) & (pf.auroc <= 1)).all()
