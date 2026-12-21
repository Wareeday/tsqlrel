from decimal import Decimal

import numpy as np
from tsqlrel.metrics import (auroc, auprc, brier, ece, reliability_bins, selective_accuracy_at_coverage, holm, prior_shift_em,
                             prior_shift_oracle, cluster_bootstrap, coverage_at_target_accuracy)


def test_auroc_known():
    y = np.array([1, 1, 0, 0]); s = np.array([0.9, 0.8, 0.3, 0.1])
    assert auroc(y, s) == 1.0
    assert auroc(y, -s) == 0.0
    assert auroc(y, np.ones(4)) == 0.5          # ties count 1/2
    assert np.isnan(auroc(np.ones(4), s))        # single class


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200); s = rng.normal(size=200) + y
    assert abs(auroc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_brier_ece_perfect_and_bad():
    y = np.array([1, 0, 1, 0]);
    assert brier(y, y) == 0.0 and ece(y, y.astype(float)) == 0.0
    assert ece(np.zeros(100), np.full(100, 0.9)) > 0.85     # confidently wrong -> large ECE


def test_binary_labels_checked_before_casting_or_single_class_shortcuts():
    for metric in (brier, ece, auroc, auprc, lambda y, s: selective_accuracy_at_coverage(y, s, 0.5)):
        for invalid in (-1, 2, 0.5, np.nan, np.inf, 0.5j):
            with np.testing.assert_raises_regex(ValueError, r"y.*0 or 1"):
                metric([0, invalid], [0.2, 0.7])
    with np.testing.assert_raises_regex(ValueError, r"0\.5.*range.*0.*1"):
        auroc([0, 0.5, 1], [0.2, 0.4, 0.7])


def test_probability_range_checked_before_clipping():
    for metric in (brier, ece):
        for invalid in (-0.01, 1.4, np.nan, np.inf, -np.inf, 0.5 + 1j, None):
            with np.testing.assert_raises_regex(ValueError, r"p.*\[0, 1\]"):
                metric([0, 1], [0.1, invalid])
        with np.testing.assert_raises_regex(ValueError, r"range.*-0\.2.*1\.4"):
            metric([0, 1], [-0.2, 1.4])
        assert metric([False, True], [0, 1]) == 0.0


def test_validate_before_rounding():
    above_one = Decimal("1.0000000000000001")
    assert float(above_one) == 1.0
    with np.testing.assert_raises_regex(ValueError, "y.*0 or 1"):
        auroc([0, above_one], [0.1, 0.9])
    with np.testing.assert_raises_regex(ValueError, "p.*1.0000000000000001"):
        brier([0, 1], [0, above_one])
    assert brier([0, 1], [Decimal("0.25"), Decimal("0.75")]) == 0.0625


def test_rankings_accept_unbounded_scores():
    y, s = [0, 1], [-2.0, 3.0]
    assert auroc(y, s) == auprc(y, s) == 1.0
    assert selective_accuracy_at_coverage(y, s, 0.5) == 1.0


def test_calibration_requires_positive_bin_count():
    y, p = [1, 0], [0.9, 0.1]
    for metric in (ece, reliability_bins):
        for count in (0, -1):
            with np.testing.assert_raises_regex(ValueError, "n_bins"):
                metric(y, p, n_bins=count)
            with np.testing.assert_raises_regex(ValueError, "n_bins"):
                metric([], [], n_bins=count)
    assert reliability_bins(y, p, n_bins=1) == [(0.5, 0.5, 2)]
    assert ece(y, p, n_bins=1) == 0.0


def test_selective_accuracy_coverage_bounds():
    y, s = [1, 0], [0.9, 0.1]
    for coverage in (-0.1, 1.1, np.nan):
        with np.testing.assert_raises_regex(ValueError, "coverage"):
            selective_accuracy_at_coverage(y, s, coverage)
    assert np.isnan(selective_accuracy_at_coverage(y, s, 0))
    assert selective_accuracy_at_coverage(y, s, 1) == 0.5


def test_selective_constant_score_gives_base_rate_everywhere():
    y = np.array([1] * 70 + [0] * 30)
    for c in (0.1, 0.33, 0.5, 0.8, 1.0):
        assert abs(selective_accuracy_at_coverage(y, np.full(100, 0.5), c) - 0.7) < 1e-9


def test_selective_perfect_score():
    y = np.array([1] * 60 + [0] * 40); s = y.astype(float)
    assert selective_accuracy_at_coverage(y, s, 0.6) == 1.0
    assert abs(selective_accuracy_at_coverage(y, s, 1.0) - 0.6) < 1e-9
    assert coverage_at_target_accuracy(y, s, 0.99) >= 0.55


def test_holm_monotone_and_known():
    adj = holm([0.01, 0.04, 0.03])
    assert abs(adj[0] - 0.03) < 1e-12 and abs(adj[2] - 0.06) < 1e-12 and abs(adj[1] - 0.06) < 1e-12


def test_em_recovers_planted_base_rate():
    rng = np.random.default_rng(1)
    src, tgt, n = 0.8, 0.5, 20000
    y = (rng.random(n) < tgt).astype(int)
    # calibrated-at-source scores: likelihood-based construction
    x = rng.normal(loc=y * 1.5, scale=1.0)
    ll = 1.5 * x - 1.125                                  # log LR for N(1.5,1) vs N(0,1)
    p = 1 / (1 + np.exp(-(ll + np.log(src / (1 - src)))))   # posterior under the source prior
    _, est = prior_shift_em(p, src)
    assert abs(est - tgt) < 0.03
    adj = prior_shift_oracle(p, src, tgt)
    assert ece(y, adj) < ece(y, p)


def test_cluster_bootstrap_resamples_clusters():
    groups = np.repeat(np.arange(10), 20)
    vals = np.repeat(np.linspace(0, 1, 10), 20)     # all variation is between clusters
    pt, lo, hi, _ = cluster_bootstrap(groups, lambda i: float(vals[i].mean()), n_boot=500, seed=0)
    assert lo < pt < hi and (hi - lo) > 0.15       # row-bootstrap would give a much narrower interval
