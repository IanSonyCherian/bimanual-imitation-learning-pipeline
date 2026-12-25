"""Validation metrics tests (known values). Run from the repo root: pytest tests/test_metrics.py -q

Groups (run one with -k):
  wilson      the interval itself (reference values from scipy.stats.binomtest(...).proportion_ci("wilson"))
  summary     success_summary, is_validated
  ttvs        time_to_validated_skill
  efficiency  data_efficiency
"""

from datetime import UTC, datetime, timedelta

import pytest

from bimanual_il import metrics as M

T0 = datetime(2026, 12, 20, 9, 0, tzinfo=UTC)


def summ(k, n):
    return M.success_summary([True] * k + [False] * (n - k))


# --------------------------------- wilson --------------------------------- #


@pytest.mark.parametrize("k,n,low,high", [
    (0, 50, 0.0, 0.071348),
    (50, 50, 0.928652, 1.0),
    (25, 50, 0.366445, 0.633555),
    (2, 3, 0.207660, 0.938508),
    (21, 50, 0.293750, 0.557666),
    (10, 50, 0.112438, 0.330371),
    (1, 1, 0.206549, 1.0),
])
def test_wilson_known_values(k, n, low, high):
    lo, hi = M.wilson_interval(k, n)
    assert lo == pytest.approx(low, abs=1e-4) and hi == pytest.approx(high, abs=1e-4)


def test_wilson_stays_in_unit_interval_and_contains_rate():
    for n in (1, 2, 7, 50, 500):
        for k in range(n + 1):
            lo, hi = M.wilson_interval(k, n)
            assert 0.0 <= lo <= hi <= 1.0
            assert lo - 1e-9 <= k / n <= hi + 1e-9  # 1e-9: float rounding at k = n


def test_wilson_narrows_with_more_episodes():
    lo10, hi10 = M.wilson_interval(5, 10)
    lo100, hi100 = M.wilson_interval(50, 100)
    assert hi100 - lo100 < hi10 - lo10


@pytest.mark.parametrize("k,n", [(0, 0), (-1, 10), (11, 10)])
def test_wilson_rejects_bad_input(k, n):
    with pytest.raises(ValueError):
        M.wilson_interval(k, n)


# --------------------------------- summary -------------------------------- #


def test_summary_counts():
    s = M.success_summary([True, False, True, True, False])
    assert (s["n"], s["successes"]) == (5, 3)
    assert s["rate"] == pytest.approx(0.6)
    lo, hi = M.wilson_interval(3, 5)
    assert (s["ci_low"], s["ci_high"]) == pytest.approx((lo, hi))


def test_summary_empty_raises():
    with pytest.raises(ValueError):
        M.success_summary([])


def test_summary_is_validated_rules():
    s = summ(25, 50)                       # rate 0.50, ci_low 0.366
    assert M.is_validated(s, 0.5, rule="point")
    assert not M.is_validated(s, 0.5, rule="lower_bound")
    assert M.is_validated(s, 0.3, rule="lower_bound")
    with pytest.raises(ValueError):
        M.is_validated(s, 0.3, rule="vibes")


# ---------------------------------- ttvs ---------------------------------- #


def ev(policy, hours_after, k, n=50, compute_s=3600.0):
    return {"policy": policy, "finished": T0 + timedelta(hours=hours_after),
            "summary": summ(k, n), "compute_s": compute_s}


def test_ttvs_first_passing_by_time_not_list_order():
    evals = [ev("act50", 5.0, 40, compute_s=5000), ev("mlp", 1.0, 0),
             ev("act25", 3.5, 30, compute_s=4500)]
    r = M.time_to_validated_skill(T0, evals, threshold=0.3)
    assert r == {"validated": True, "policy": "act25", "hours": pytest.approx(3.5),
                 "compute_hours": pytest.approx(1.25)}


def test_ttvs_none_validated():
    r = M.time_to_validated_skill(T0, [ev("mlp", 1.0, 0), ev("cnn", 2.0, 3)], threshold=0.3)
    assert r == {"validated": False, "policy": None, "hours": None, "compute_hours": None}


def test_ttvs_rule_changes_the_answer():
    evals = [ev("act25", 2.0, 20), ev("act50", 4.0, 30)]   # ci_low 0.274 vs 0.462
    assert M.time_to_validated_skill(T0, evals, 0.3, rule="point")["policy"] == "act25"
    assert M.time_to_validated_skill(T0, evals, 0.3, rule="lower_bound")["policy"] == "act50"


def test_ttvs_ignores_evaluations_before_data_ready():
    r = M.time_to_validated_skill(T0, [ev("old", -2.0, 50), ev("act25", 2.0, 40)], 0.3)
    assert r["policy"] == "act25" and r["hours"] == pytest.approx(2.0)


# ------------------------------- efficiency ------------------------------- #


def test_efficiency_more_data_helped():
    r = M.data_efficiency(summ(10, 50), summ(40, 50), 25, 50)
    assert r["rate_small"] == pytest.approx(0.2) and r["rate_large"] == pytest.approx(0.8)
    assert r["gain"] == pytest.approx(0.6)
    assert r["gain_per_10_demos"] == pytest.approx(0.24)
    assert r["intervals_overlap"] is False and r["verdict"] == "more data helped"


def test_efficiency_no_clear_difference():
    r = M.data_efficiency(summ(20, 50), summ(25, 50), 25, 50)
    assert r["intervals_overlap"] is True and r["verdict"] == "no clear difference"
    assert r["gain"] == pytest.approx(0.1)


def test_efficiency_more_data_hurt():
    r = M.data_efficiency(summ(40, 50), summ(10, 50), 25, 50)
    assert r["verdict"] == "more data hurt" and r["gain"] == pytest.approx(-0.6)


def test_efficiency_rejects_bad_counts():
    with pytest.raises(ValueError):
        M.data_efficiency(summ(10, 50), summ(20, 50), 50, 50)
