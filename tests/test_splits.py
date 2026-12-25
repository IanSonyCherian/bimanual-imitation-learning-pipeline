"""Split and subsets tests. Run from the repo root: pytest tests/test_splits.py -v"""

import numpy as np
import pytest

from bimanual_il import splits as sp
from bimanual_il.data_quality import EpisodeReport, Issue, check_dataset
from bimanual_il.synthetic import make_planted_dataset

IDS = list(range(50))


# --- usable_episodes ---------------------------------------------------------


def test_usable_skips_flagged_and_sorts():
    reports = [
        EpisodeReport(7, 400),
        EpisodeReport(3, 400, issues=[Issue("IDLE", "x")]),
        EpisodeReport(1, 400),
    ]
    assert sp.usable_episodes(reports) == [1, 7]


def test_usable_with_planted_dataset():
    episodes, planted = make_planted_dataset()
    usable = sp.usable_episodes(check_dataset(episodes))
    assert usable == sorted(set(range(12)) - set(planted))


# --- split_episodes ----------------------------------------------------------


def test_split_no_episode_in_both():
    train, val = sp.split_episodes(IDS, val_fraction=0.1, seed=0)
    assert not set(train) & set(val)
    assert sorted(train + val) == IDS


def test_split_sizes():
    train, val = sp.split_episodes(IDS, val_fraction=0.1, seed=0)
    assert (len(train), len(val)) == (45, 5)


def test_split_sorted_python_ints():
    train, val = sp.split_episodes(IDS, val_fraction=0.2, seed=1)
    assert train == sorted(train) and val == sorted(val)
    assert all(type(i) is int for i in train + val)


def test_split_reproducible():
    assert sp.split_episodes(IDS, 0.1, seed=0) == sp.split_episodes(IDS, 0.1, seed=0)


def test_split_seed_matters():
    assert sp.split_episodes(IDS, 0.1, seed=0) != sp.split_episodes(IDS, 0.1, seed=1)


def test_split_ignores_input_order():
    shuffled = list(np.random.default_rng(123).permutation(IDS))
    assert sp.split_episodes(shuffled, 0.1, seed=0) == sp.split_episodes(IDS, 0.1, seed=0)


def test_split_small_sets_keep_one_val_and_one_train():
    assert tuple(map(len, sp.split_episodes([4, 9], val_fraction=0.01))) == (1, 1)
    assert tuple(map(len, sp.split_episodes([4, 9, 11], val_fraction=0.99))) == (1, 2)


@pytest.mark.parametrize("ids, frac", [([1], 0.1), ([], 0.1), (IDS, 0.0), (IDS, 1.0), (IDS, -0.2)])
def test_split_rejects_bad_input(ids, frac):
    with pytest.raises(ValueError):
        sp.split_episodes(ids, val_fraction=frac)


# --- make_subset ---------------------------------------------------------------


def test_subset_size_and_membership():
    sub = sp.make_subset(IDS, 25, seed=0)
    assert len(sub) == 25 and len(set(sub)) == 25
    assert set(sub) <= set(IDS)
    assert sub == sorted(sub) and all(type(i) is int for i in sub)


def test_subset_reproducible_and_order_independent():
    shuffled = list(np.random.default_rng(7).permutation(IDS))
    assert sp.make_subset(IDS, 25, seed=0) == sp.make_subset(shuffled, 25, seed=0)


def test_subset_seed_matters():
    assert sp.make_subset(IDS, 25, seed=0) != sp.make_subset(IDS, 25, seed=1)


def test_subsets_are_nested():
    small, mid, full = (sp.make_subset(IDS, n, seed=3) for n in (10, 25, 50))
    assert set(small) <= set(mid) <= set(full)
    assert full == IDS


@pytest.mark.parametrize("n", [0, -1, 51])
def test_subset_rejects_bad_n(n):
    with pytest.raises(ValueError):
        sp.make_subset(IDS, n)


# --- frame_indices --------------------------------------------------------------


def test_frame_indices_example():
    col = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    out = sp.frame_indices(col, [0, 2])
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, [0, 1, 2, 5, 6, 7])


def test_frame_level_no_leakage():
    col = np.repeat(np.arange(50), 400)  # 50 episodes x 400 frames, like the real dataset
    train, val = sp.split_episodes(list(range(50)), 0.1, seed=0)
    f_train, f_val = sp.frame_indices(col, train), sp.frame_indices(col, val)
    assert len(np.intersect1d(f_train, f_val)) == 0
    assert len(f_train) + len(f_val) == 20_000
    assert set(col[f_val]) == set(val)  # every val frame comes from a val episode


def test_frame_indices_unknown_episode_is_empty():
    assert len(sp.frame_indices(np.array([0, 0, 1]), [5])) == 0


# --- manifest --------------------------------------------------------------------------


def test_manifest_roundtrip(tmp_path):
    train, val = sp.split_episodes(IDS, 0.1, seed=0)
    m = {"seed": 0, "train": train, "val": val, "subsets": {"25": sp.make_subset(IDS, 25)}}
    path = sp.write_manifest(tmp_path / "splits.json", m)
    assert sp.read_manifest(path) == m
