"""PAWS-X から多言語「同一Claim」検索タスクを組み立て、Recall@10 / MRR で評価するための共通コード。

notebook 側から `from claimret import ...` で使う。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PAWSX_LANGS = ["en", "de", "es", "fr", "ja", "ko", "zh"]
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------
def load_pawsx(split: str = "test", langs=PAWSX_LANGS) -> dict[str, pd.DataFrame]:
    """言語ごとの PAWS-X を読み込む。全言語で id の並びが英語と一致することを確認する。"""
    from datasets import load_dataset

    dfs = {}
    for lang in langs:
        df = load_dataset("google-research-datasets/paws-x", lang, split=split).to_pandas()
        df["sentence1"] = df["sentence1"].str.strip()
        df["sentence2"] = df["sentence2"].str.strip()
        dfs[lang] = df.reset_index(drop=True)
    ref = dfs[langs[0]]["id"].tolist()
    for lang, df in dfs.items():
        assert df["id"].tolist() == ref, f"{lang}: id order differs"
    return dfs


def load_flores(split: str = "devtest", langs: list[str] | None = None) -> pd.DataFrame:
    """FLORES-200（列 = 言語コード, 行 = 文 id）を返す。

    MTEB の parquet 版（ungated）を使う。Meta 公式 flores200_dataset.tar.gz と
    204言語 × dev/devtest で照合し、差分は文頭・文末の空白のみであることを確認済み（strip で完全一致）。
    """
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download("mteb/flores", f"{split}.parquet", repo_type="dataset"))
    df = df[[c for c in df.columns if len(c) > 4 and c[3] == "_"]]
    if langs is not None:
        df = df[langs]
    return df.apply(lambda col: col.str.strip()).reset_index(drop=True)


@dataclass
class RetrievalTask:
    """1つの言語ペア (query_lang -> corpus_lang) の検索タスク。

    文の同一性は英語原文（en の sentence1 / sentence2）をキーにして判定する。
    """

    query_lang: str
    corpus_lang: str
    query_keys: list[str]
    query_texts: list[str]
    corpus_keys: list[str]
    corpus_texts: list[str]
    gold: list[set[int]]  # query i の正解 corpus index 集合
    exclude: list[set[int]]  # query i のランキングから除外する corpus index（自分自身・ラベル不一致）
    meta: dict = field(default_factory=dict)


def build_task(
    dfs: dict[str, pd.DataFrame],
    query_lang: str,
    corpus_lang: str,
    hard_negatives: bool = True,
) -> RetrievalTask:
    """PAWS-X の test から検索タスクを作る。

    - query  : label=1 ペアの sentence1（query_lang）
    - corpus : sentence2（corpus_lang）。hard_negatives=True なら label=0 ペアの sentence2 も含める
    - gold   : en / query_lang / corpus_lang の3つ全てで label=1 のペアの sentence2
    - 除外   : query と同一の英語原文を持つ corpus 文、および en=1 だが翻訳側で label=0 になった
               （＝翻訳で言い換え関係が崩れた疑いのある）ペアの sentence2
    """
    en = dfs["en"]
    qa, cb = dfs[query_lang], dfs[corpus_lang]
    q_key = en["sentence1"].tolist()
    c_key = en["sentence2"].tolist()
    lab_en = en["label"].to_numpy()
    positive = (lab_en == 1) & (qa["label"].to_numpy() == 1) & (cb["label"].to_numpy() == 1)
    ambiguous = (lab_en == 1) & ~positive

    # corpus（英語原文で重複排除。テキストは初出行の訳文を使う）
    in_corpus = np.ones(len(en), bool) if hard_negatives else (lab_en == 1)
    corpus_keys, corpus_texts, c_index = [], [], {}
    for i in np.flatnonzero(in_corpus):
        k = c_key[i]
        if k not in c_index:
            c_index[k] = len(corpus_keys)
            corpus_keys.append(k)
            corpus_texts.append(cb["sentence2"].iat[i])

    # query
    query_keys, query_texts, q_index, gold, exclude = [], [], {}, [], []
    for i in np.flatnonzero(positive):
        k = q_key[i]
        if k not in q_index:
            q_index[k] = len(query_keys)
            query_keys.append(k)
            query_texts.append(qa["sentence1"].iat[i])
            ex = {c_index[k]} if k in c_index else set()
            gold.append(set())
            exclude.append(ex)
        gold[q_index[k]].add(c_index[c_key[i]])
    for i in np.flatnonzero(ambiguous):
        k = q_key[i]
        if k in q_index and c_key[i] in c_index:
            exclude[q_index[k]].add(c_index[c_key[i]])
    for g, ex in zip(gold, exclude):
        ex -= g

    return RetrievalTask(
        query_lang, corpus_lang, query_keys, query_texts, corpus_keys, corpus_texts, gold, exclude,
        meta={"hard_negatives": hard_negatives, "n_ambiguous_rows": int(ambiguous.sum())},
    )


def build_flores_task(flores: pd.DataFrame, query_lang: str, corpus_lang: str) -> RetrievalTask:
    """FLORES の対訳検索: 言語 A の文 i に対し、言語 B の全文から文 i（同じ原文の翻訳）を探す。"""
    n = len(flores)
    return RetrievalTask(
        query_lang, corpus_lang,
        query_keys=list(range(n)), query_texts=flores[query_lang].tolist(),
        corpus_keys=list(range(n)), corpus_texts=flores[corpus_lang].tolist(),
        gold=[{i} for i in range(n)], exclude=[set() for _ in range(n)],
    )


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------
def gold_ranks(scores: np.ndarray, task: RetrievalTask) -> list[np.ndarray]:
    """scores: (n_query, n_corpus) 類似度。各 query の正解文の順位（1始まり）を返す。

    除外対象はランキングから取り除く。同点は悲観的に（正解を下位に）数える。
    """
    ranks = []
    for i, (g, ex) in enumerate(zip(task.gold, task.exclude)):
        s = scores[i].astype(np.float64).copy()
        if ex:
            s[list(ex)] = -np.inf
        g = np.fromiter(g, int)
        ranks.append(np.array([(s >= s[j]).sum() for j in g]))
    return ranks


def metrics_from_ranks(ranks: list[np.ndarray], k: int = 10) -> dict[str, float]:
    """
    - Recall@k : 正解文のうち上位 k 件に入った割合（query ごとに計算して平均）
    - Hit@k    : 正解が1件でも上位 k 件に入った query の割合
    - Acc@1    : 1位が正解の query の割合
    - MRR      : 最上位の正解の逆順位の平均（全件ランキング・打ち切りなし）
    - MRR@k    : 上記を k 位で打ち切ったもの（k 位より下は 0）
    """
    first = np.array([r.min() for r in ranks])
    return {
        f"Recall@{k}": float(np.mean([(r <= k).mean() for r in ranks])),
        f"Hit@{k}": float(np.mean(first <= k)),
        "Acc@1": float(np.mean(first == 1)),
        "MRR": float(np.mean(1.0 / first)),
        f"MRR@{k}": float(np.mean(np.where(first <= k, 1.0 / first, 0.0))),
        "n_query": len(ranks),
    }


def evaluate(q_emb: np.ndarray, c_emb: np.ndarray, task: RetrievalTask, k: int = 10) -> dict[str, float]:
    """L2 正規化済み埋め込みのコサイン類似度で全件ランキングして評価する。"""
    scores = q_emb @ c_emb.T
    return metrics_from_ranks(gold_ranks(scores, task), k=k)


# ---------------------------------------------------------------------------
# エンコード（キャッシュ付き）
# ---------------------------------------------------------------------------
class CachedEncoder:
    """テキスト -> 埋め込み をキャッシュする。encode_fn(list[str]) -> np.ndarray（L2正規化済み）"""

    def __init__(self, name: str, encode_fn):
        self.name = name
        self.encode_fn = encode_fn
        self.path = CACHE_DIR / f"emb_{name.replace('/', '__')}.npz"
        self.cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=True)
            self.cache = dict(zip(z["texts"].tolist(), z["embs"]))

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = sorted({t for t in texts if t not in self.cache})
        if todo:
            embs = self.encode_fn(todo)
            self.cache.update(zip(todo, embs))
            self.save()
        return np.stack([self.cache[t] for t in texts])

    def save(self):
        CACHE_DIR.mkdir(exist_ok=True)
        texts = list(self.cache)
        np.savez(self.path, texts=np.array(texts, dtype=object), embs=np.stack([self.cache[t] for t in texts]))


def default_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def sentence_transformer_encoder(model_name: str, batch_size: int = 64, prefix: str = "") -> CachedEncoder:
    """SentenceTransformer をキャッシュ付きで包む。モデルは初回のエンコード時に読み込む（キャッシュだけで済めば読まない）。

    prefix: multilingual-e5 系は入力の先頭に "query: " を付ける（対称タスクでは両側とも query:）。
    """
    from sentence_transformers import SentenceTransformer

    model = None

    def fn(texts):
        nonlocal model
        if model is None:
            model = SentenceTransformer(model_name, device=default_device())
        return model.encode([prefix + t for t in texts], batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=True)

    return CachedEncoder(model_name, fn)
