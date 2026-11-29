"""採点の確率と正解から、レベルごとの統合の基準線 τ を決める。

誤って統合するより、統合し損ねる方がましと考え、F_beta（beta < 1 で適合率を重く見る）が最大の線を選ぶ。
"""
from __future__ import annotations

import numpy as np

from .afs import THR
from .judge import p_merge

GRID = [round(float(x), 3) for x in np.arange(0.05, 0.951, 0.05)] + [0.97, 0.98, 0.99, 0.995]
LEVELS = (1, 2, 3, 4)


def _pr(y: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    tp = int((y & t).sum())
    pr = tp / y.sum() if y.sum() else 0.0
    rc = tp / t.sum() if t.sum() else 0.0
    return pr, rc


def f_beta(pr: float, rc: float, beta: float) -> float:
    return (1 + beta ** 2) * pr * rc / (beta ** 2 * pr + rc) if pr + rc else 0.0


def decide(probs: list, level: int, tau: float) -> np.ndarray:
    """採点できなかった組（None）は「まとめない」扱い"""
    return np.array([p is not None and p_merge(p, level) >= tau for p in probs])


def truth(pairs: list[dict], level: int) -> np.ndarray:
    return np.array([x["score"] >= THR[level] for x in pairs])


def tune(probs: list, pairs: list[dict], beta: float = 0.5, grid=GRID) -> dict:
    """レベルごとに F_beta が最大の線を選ぶ。同点なら小さい線を残す"""
    out = {}
    for k in LEVELS:
        t = truth(pairs, k)
        best = None
        for th in grid:
            pr, rc = _pr(decide(probs, k, th), t)
            f = f_beta(pr, rc, beta)
            if best is None or f > best[0] + 1e-9:
                best = (f, th, pr, rc)
        out[k] = {"tau": best[1], "f_beta": round(best[0], 3), "precision": round(best[2], 3), "recall": round(best[3], 3)}
    return out


def evaluate(probs: list, pairs: list[dict], tau: dict) -> dict:
    out = {}
    for k in LEVELS:
        y, t = decide(probs, k, tau[k]), truth(pairs, k)
        pr, rc = _pr(y, t)
        out[k] = {"merge": int(y.sum()), "should_merge": int(t.sum()), "precision": round(pr, 3), "recall": round(rc, 3),
                  "accuracy": round(float((y == t).mean()), 3)}
    return out
