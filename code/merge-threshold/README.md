# 統合の基準線を公開データで決める

[現在の研究](../../research/current/README.md)の一部です。判断用LLMが2群の違いを6段の確率で採点し、レベルごとに「どれくらい確信があれば統合するか」の基準線を、公開データ AFS で決める部分を切り出しました。

共同研究のデータ（Xの投稿）を使う部分は入れていません。ここにあるのは、公開データだけで動く部分です。採点の結果と数値も入れていません。

## 流れ

1. AFS（Argument Facet Similarity。議論文の対に、人が近さを0〜5で付けたデータ）から、近さの段ごとに標本を取ります
2. 各対を「投稿1件の群」どうしとして、判断用LLMに6段の確率で採点させます
3. レベル k で「まとめてよい」確率を、P(段 ≥ T_k) とします（レベル1＝段4以上、レベル2＝段3以上、レベル3＝段2以上、レベル4＝段1以上）
4. 人の近さを正解にして、レベルごとに F_β が最大になる線を選びます。誤って統合するよりも統合し損ねる方がましだと考え、既定では β = 0.5 として適合率を重く見ています

## 中身

| ファイル | 内容 |
|---|---|
| `merge_threshold/judge.py` | 6段の判定基準（英語の指示文）、判断用LLM（Jev）の呼び出し、P(段 ≥ T_k) の計算 |
| `merge_threshold/afs.py` | AFS の読み込み、標本の取り方、群の書式への変換 |
| `merge_threshold/tune.py` | 基準線の選び方（F_β 最大）と、適合率・再現率の計算 |
| `run_afs.py` | 採点して線を決めるスクリプト |
| `tests/` | API を使わずに確かめられる部分のテスト |

`judge.py` の判定基準には2つの版があります。`v3` は、段4を「同じ論点・同じ立場で、具体性や理由が違う」にした版です。

## 動かし方

```bash
pip install -r requirements.txt
python -m pytest                     # API なしで動くテスト

export JEV_API_KEY=...               # 判断用LLM（Jev）の API キー
python run_afs.py --afs-dir path/to/afs --out probs.json
```

`--afs-dir` には、AFS の `ArgPairs_DP.csv`・`ArgPairs_GC.csv`・`ArgPairs_GM.csv` を置いたフォルダを指定します。採点は `probs.json` に保存し、次からは使い回します。

## 出典

- Amita Misra, Brian Ecker, and Marilyn Walker. Measuring the Similarity of Sentential Arguments in Dialogue. Proceedings of SIGDIAL 2016.
