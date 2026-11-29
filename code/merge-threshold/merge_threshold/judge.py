"""判断用LLM（Jev）で、2 つの群の主張の近さを 6 段（0〜5、低い順）の確率で採点する。

- API：POST https://api.typesafe.ai/v1/systemone（Score 型の質問）。キーは環境変数 JEV_API_KEY
- レベル k で「まとめてよい」確率 = P(段 >= T_k)
  T：レベル 1 = 4 以上（具体性・言い方の違いまで）、レベル 2 = 3 以上、レベル 3 = 2 以上、レベル 4 = 1 以上
- 指示・段の文は英語
"""
from __future__ import annotations

import os
import time

import requests

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"

# レベル k で「まとめてよい」とする段の下限
T = {1: 4, 2: 3, 3: 2, 4: 1}

CRITERIA_V1 = [
    "Different topics: A and B are not even about the same broad topic.",
    "Same broad topic only: A and B talk about different targets (people, events, policies) and different issues.",
    "Same target, different issue: A and B talk about the same target (person, event, policy) but address different issues or aspects of it.",
    "Same issue, different stance: A and B address the same issue (the same aspect of the same target) but take different or opposite stances (support vs. oppose, criticism vs. defense).",
    "Same claim, different specificity: A and B make the same claim with the same stance; one side is more specific or adds details.",
    "Same claim, different wording only: A and B make the same claim with the same stance and the same level of detail; only the wording differs.",
]
# 段 4 を「同じ論点・同じ立場（具体性や理由が違ってよい）」にした版。段 3 から段 4 で立場と主張が一度に同じになり、
# 「同じ論点・同じ立場で理由が違う」組がどの段にも入らなかったため
CRITERIA_V3 = CRITERIA_V1[:4] + [
    "Same issue, same stance, different specificity or reasons: A and B address the same issue with the same stance "
    "(both support or both oppose the same thing); they may differ in how specific or detailed they are, or in the reasons they give.",
    "Same claim, different wording only: A and B make the same claim with the same stance, the same reasons, and the same level of detail; only the wording differs.",
]
CRITERIA = {"v1": CRITERIA_V1, "v3": CRITERIA_V3}

INSTRUCTIONS = (
    "The state shows two clusters of posts, A and B (label, summary, and sample posts of each). "
    "Judge how close the main claims of cluster A and cluster B are, by the overall tendency of each cluster "
    "(a few off-topic posts may be mixed in). Ignore the function of posts (claim, call to action, question, emotion, information). "
    "Each post shows its own text, the text it replies to or quotes, and an LLM rewrite with context; trust the post's own text when they disagree."
)
# 起点の投稿（全員が反応している投稿）を、共通の対象に数えないための指示
ROOT_RULE = (
    " All posts respond (directly or via chains) to the root post shown in the state. Do NOT count the root post itself, "
    "or the person/event it is about, as a shared target: if A and B share only that they react to the root post or its subject, "
    "judge them by the specific things each cluster says about it (what is criticized, defended, asked, or spread)."
)

RETRY_STATUS = (429, 500, 502, 503, 529)


def _key() -> str:
    k = os.environ.get("JEV_API_KEY", "")
    if not k:
        raise RuntimeError("環境変数 JEV_API_KEY が設定されていない")
    return k


def score(state: dict, root_rule: bool = False, version: str = "v3", session: requests.Session | None = None) -> list[float] | None:
    """state（群 A・B の見出し・要約・投稿例など）を採点し、段 0〜5 の確率のリストを返す。失敗したら None"""
    criteria = CRITERIA[version]
    q = {"closeness": {"type": "score", "instructions": INSTRUCTIONS + (ROOT_RULE if root_rule else ""), "criteria": criteria}}
    s = session or requests.Session()
    for attempt in range(6):
        try:
            r = s.post(URL, json={"model": MODEL, "state": state, "questions": q},
                       headers={"Authorization": f"Bearer {_key()}"}, timeout=120)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code in RETRY_STATUS:
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200:
            return None
        p = r.json()["answers"]["closeness"]["probabilities"]
        return [float(p[str(i)]) for i in range(len(criteria))]
    return None


def p_merge(probs: list[float] | None, level: int) -> float | None:
    """レベル level で「まとめてよい」確率 = P(段 >= T_level)"""
    return None if probs is None else sum(probs[T[level]:])
