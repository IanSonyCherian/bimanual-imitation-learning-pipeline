"""Data quality check tests. Run from the repo root: pytest tests/test_data_quality.py -v"""

import numpy as np
import pytest

from bimanual_il import data_quality as dq
from bimanual_il.episode import JOINT_NAMES, Episode
from bimanual_il.synthetic import (
    darken,
    freeze_camera,
    inject_non_finite,
    inject_spike,
    make_clean_dataset,
    make_episode,
    make_idle,
    make_planted_dataset,
    truncate,
)

CFG = dq.QualityConfig()


@pytest.fixture(scope="module")
def clean():
    return make_clean_dataset(n=8)


@pytest.fixture(scope="module")
def ep(clean):
    return clean[0]


# --- longest_true_run --------------------------------------------------------


@pytest.mark.parametrize(
    "mask, expected",
    [
        ([], 0),
        ([0, 0, 0], 0),
        ([1, 1, 1, 1], 4),
        ([0, 1, 1, 0, 1, 1, 1, 0], 3),
        ([1, 0, 1], 1),
        ([1, 1, 0, 0, 1], 2),
    ],
)
def test_longest_true_run(mask, expected):
    assert dq.longest_true_run(np.array(mask, dtype=bool)) == expected


# --- length ------------------------------------------------------------------


def test_length_ok(ep):
    assert dq.check_length(ep, CFG) is None


def test_length_too_short(ep):
    issue = dq.check_length(truncate(ep, 120), CFG)
    assert issue is not None and issue.code == dq.LENGTH


def test_length_too_long():
    long_ep = make_episode(0, length=600)
    issue = dq.check_length(long_ep, CFG)
    assert issue is not None and issue.code == dq.LENGTH


def test_length_mismatched_streams(ep):
    bad = Episode(ep.index, ep.state, ep.action, ep.images[:-3], ep.fps)
    issue = dq.check_length(bad, CFG)
    assert issue is not None and issue.code == dq.LENGTH


# --- finite ------------------------------------------------------------------


def test_finite_ok(ep):
    assert dq.check_finite(ep) is None


def test_non_finite_action(ep):
    issue = dq.check_finite(inject_non_finite(ep))
    assert issue is not None and issue.code == dq.NON_FINITE


def test_non_finite_state(ep):
    bad = Episode(ep.index, ep.state.copy(), ep.action, ep.images, ep.fps)
    bad.state[10, 0] = -np.inf
    issue = dq.check_finite(bad)
    assert issue is not None and issue.code == dq.NON_FINITE


# --- action range ------------------------------------------------------------


def _ramp_episode(index: int) -> Episode:
    a = np.tile(np.linspace(0.0, 1.0, 101, dtype=np.float32)[:, None], (1, 14))
    return Episode(index, a.copy(), a, np.zeros((101, 4, 4, 3), np.uint8))


def test_bounds_known_values():
    cfg = dq.QualityConfig(range_quantiles=(0.0, 1.0), range_margin=0.1)
    low, high = dq.compute_action_bounds([_ramp_episode(0), _ramp_episode(1)], cfg)
    assert low.shape == (14,) and high.shape == (14,)
    np.testing.assert_allclose(low, -0.1, atol=1e-6)
    np.testing.assert_allclose(high, 1.1, atol=1e-6)


def test_bounds_ignore_non_finite():
    cfg = dq.QualityConfig(range_quantiles=(0.0, 1.0), range_margin=0.1)
    bad = _ramp_episode(1)
    bad.action[50, 2] = np.nan
    bad.action[51, 2] = np.inf
    bad.action[52, 3] = -np.inf
    low, high = dq.compute_action_bounds([_ramp_episode(0), bad], cfg)
    assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))
    np.testing.assert_allclose(low, -0.1, atol=1e-6)
    np.testing.assert_allclose(high, 1.1, atol=1e-6)


def test_bounds_robust_to_one_spike(clean):
    _, high = dq.compute_action_bounds(clean + [inject_spike(clean[0], value=50.0)], CFG)
    assert high[9] < 5.0  # 5 spike frames out of 3600 must not move the upper bound


def test_range_ok(clean, ep):
    low, high = dq.compute_action_bounds(clean, CFG)
    assert dq.check_action_range(ep, low, high) is None


def test_range_spike_names_joint(clean, ep):
    low, high = dq.compute_action_bounds(clean, CFG)
    issue = dq.check_action_range(inject_spike(ep, joint=9), low, high)
    assert issue is not None and issue.code == dq.ACTION_RANGE
    assert JOINT_NAMES[9] in issue.message


def test_range_ignores_inf(clean, ep):
    low, high = dq.compute_action_bounds(clean, CFG)
    assert dq.check_action_range(inject_non_finite(ep), low, high) is None


# --- dark frames -------------------------------------------------------------


def test_dark_ok(ep):
    assert dq.check_dark_frames(ep, CFG) is None


def test_dark_single_frame_tolerated(ep):
    assert dq.check_dark_frames(darken(ep, n_frames=1), CFG) is None


def test_dark_detected(ep):
    issue = dq.check_dark_frames(darken(ep, n_frames=40), CFG)
    assert issue is not None and issue.code == dq.DARK_FRAMES


# --- frozen camera -----------------------------------------------------------


def test_frozen_ok(ep):
    assert dq.check_frozen_camera(ep, CFG) is None


def test_frozen_detected(ep):
    issue = dq.check_frozen_camera(freeze_camera(ep, n_frames=60), CFG)
    assert issue is not None and issue.code == dq.FROZEN_CAMERA


def test_frozen_short_glitch_tolerated(ep):
    assert dq.check_frozen_camera(freeze_camera(ep, n_frames=5), CFG) is None


def test_static_image_with_static_robot_is_not_frozen(ep):
    still = Episode(
        ep.index,
        np.repeat(ep.state[:1], len(ep), axis=0),
        ep.action,
        np.repeat(ep.images[:1], len(ep), axis=0),
        ep.fps,
    )
    assert dq.check_frozen_camera(still, CFG) is None


# --- idle ----------------------------------------------------------------------


def test_idle_ok(ep):
    assert dq.check_idle(ep, CFG) is None


def test_idle_detected(ep):
    issue = dq.check_idle(make_idle(ep, n_frames=150), CFG)  # 3 s at 50 Hz
    assert issue is not None and issue.code == dq.IDLE


def test_idle_short_pause_tolerated(ep):
    assert dq.check_idle(make_idle(ep, n_frames=50), CFG) is None  # 1 s


def test_idle_uses_fps(ep):
    slow = make_idle(ep, n_frames=60)
    slow.fps = 25.0  # 60 frames at 25 Hz = 2.4 s
    issue = dq.check_idle(slow, CFG)
    assert issue is not None and issue.code == dq.IDLE


# --- whole dataset -------------------------------------------------------------


def test_planted_dataset_exactly_four_flagged():
    episodes, planted = make_planted_dataset()
    reports = dq.check_dataset(episodes)
    assert [r.index for r in reports] == [e.index for e in episodes]
    flagged = {r.index: {i.code for i in r.issues} for r in reports if not r.ok}
    assert flagged == {idx: {code} for idx, code in planted.items()}


def test_report_ranges(clean):
    reports = dq.check_dataset(clean)
    for r, e in zip(reports, clean):
        assert r.length == len(e)
        assert len(r.action_min) == 14 and len(r.action_max) == 14
        assert all(type(v) is float for v in r.action_min + r.action_max)
        np.testing.assert_allclose(r.action_min, e.action.min(axis=0), atol=1e-6)


def test_mismatched_episode_does_not_crash(clean):
    e = clean[1]
    bad = Episode(e.index, e.state, e.action, e.images[:-3], e.fps)
    reports = dq.check_dataset(clean[:1] + [bad] + clean[2:])
    assert dq.LENGTH in {i.code for i in reports[1].issues}


def test_write_report(tmp_path):
    episodes, _ = make_planted_dataset()
    md = dq.write_report(dq.check_dataset(episodes), tmp_path)
    text = md.read_text()
    assert "flagged: 4" in text
    assert (tmp_path / "report.json").exists()
