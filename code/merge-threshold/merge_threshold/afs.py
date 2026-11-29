"""公開データ AFS（Argument Facet Similarity, Misra et al., SIGDIAL 2016）を、統合の判断の物差しにする。

- AFS は議論文の対に、人が近さを 0〜5 で付けたデータ（ArgPairs_DP.csv / ArgPairs_GC.csv / ArgPairs_GM.csv）
- 標本：近さの段 [0,1) は全件、[1,2)・[2,3)・[3,4)・[4,5] から 69 組ずつ（乱数 44）
- 各組を「投稿 1 件の群」どうしとして判断用LLMに採点させる
- 正解：レベル 1 = 近さ 4 以上、レベル 2 = 3 以上、レベル 3 = 2 以上、レベル 4 = 1 以上なら「まとめてよい」
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

THR = {1: 4.0, 2: 3.0, 3: 2.0, 4: 1.0}
ROOT = "起点の投稿はない（オンライン討論の議論文から取った文）"
PER_BIN, SEED, CLIP = 69, 44, 400


def load(afs_dir: str | Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(afs_dir) / "ArgPairs_*.csv")))
    if not files:
        raise FileNotFoundError(f"{afs_dir} に ArgPairs_*.csv がない")
    return pd.concat([pd.read_csv(p, encoding="latin1").assign(topic=Path(p).stem[-2:]) for p in files], ignore_index=True)


def sample(d: pd.DataFrame, per_bin: int = PER_BIN, seed: int = SEED) -> list[dict]:
    d = d.copy()
    d["bin"] = np.floor(d["regression_label"].clip(upper=4.999)).astype(int)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(5):
        x = d[d["bin"] == b]
        take = x if b == 0 else x.iloc[sorted(rng.choice(len(x), per_bin, replace=False))]
        rows += [{"topic": r.topic, "s1": r.sentence_1, "s2": r.sentence_2, "score": round(float(r.regression_label), 3)}
                 for r in take.itertuples()]
    return rows


def clip(t: str, n: int = CLIP) -> str:
    return " ".join(str(t).split())[:n]


def cluster_text(name: str, pid: str, text: str) -> str:
    """議論文 1 件を、手法で使う群の書式（見出し・要約・投稿の例）に入れる"""
    return (f"■ クラスタ {name}（1 件）\nラベル：（なし。投稿 1 件だけのクラスタ）\n要約：（なし）\n中心に近い投稿：\n"
            f"[{pid}]（議論文）本文：{clip(text)}\n無作為に選んだ投稿：\n（なし）")


def state_of(pair: dict, root_rule: bool = False) -> dict:
    st = {"cluster A": cluster_text("A", "P00000", pair["s1"]), "cluster B": cluster_text("B", "P00001", pair["s2"])}
    return {"root post": ROOT, **st} if root_rule else st
