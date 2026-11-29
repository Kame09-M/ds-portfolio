"""API を使わずに確かめられる部分のテスト"""
import numpy as np
import pandas as pd
import pytest

from merge_threshold import afs, judge, tune


def onehot(stage):
    p = [0.0] * 6
    p[stage] = 1.0
    return p


def test_p_merge_levels():
    p = [0.1, 0.1, 0.2, 0.2, 0.3, 0.1]
    assert judge.p_merge(p, 1) == pytest.approx(0.4)   # 段 4 以上
    assert judge.p_merge(p, 4) == pytest.approx(0.9)   # 段 1 以上
    assert judge.p_merge(None, 1) is None


def test_criteria_have_six_stages():
    assert all(len(c) == 6 for c in judge.CRITERIA.values())


def test_tune_recovers_perfect_judge():
    # 採点が人の近さと一致していれば、どのレベルも適合率・再現率が 1 になる線がある
    pairs = [{"score": s + 0.5} for s in range(5) for _ in range(10)]
    probs = [onehot(int(x["score"])) for x in pairs]
    res = tune.tune(probs, pairs)
    for k in tune.LEVELS:
        assert res[k]["precision"] == 1.0 and res[k]["recall"] == 1.0


def test_failed_scores_count_as_no_merge():
    pairs = [{"score": 4.5}, {"score": 4.5}]
    y = tune.decide([onehot(5), None], 1, 0.5)
    assert y.tolist() == [True, False]
    assert tune.evaluate([onehot(5), None], pairs, {k: 0.5 for k in tune.LEVELS})[1]["recall"] == 0.5


def test_sample_takes_all_of_lowest_bin_and_fixed_count_elsewhere():
    labels = np.r_[[0.5] * 5, np.repeat([1.5, 2.5, 3.5, 4.5], 100)]   # 丸めても段が変わらない値
    d = pd.DataFrame({"regression_label": labels,
                      "sentence_1": "a", "sentence_2": "b", "topic": "GC"})
    s = afs.sample(d, per_bin=20)
    bins = np.floor(np.clip([x["score"] for x in s], None, 4.999)).astype(int)
    assert (bins == 0).sum() == 5
    assert all((bins == b).sum() == 20 for b in range(1, 5))
    assert s == afs.sample(d, per_bin=20)   # 乱数を固定しているので同じ標本


def test_state_of_root_rule():
    st = afs.state_of({"s1": "x", "s2": "y"}, root_rule=True)
    assert set(st) == {"root post", "cluster A", "cluster B"}
    assert "root post" not in afs.state_of({"s1": "x", "s2": "y"})
