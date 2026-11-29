# 多言語の同一Claim検索：埋め込みモデルの比較

富士通の研究員インターンシップで行った、公開データでの埋め込みモデルの比較を、公開データだけで再現できる形にまとめました。社内のデータは使っていません。

ある言語の文を検索語にして、別の言語で書かれた同じ意味の文（同一Claim）を見つけられるかを、モデルごとに測ります。

## 中身

| ファイル | 内容 |
|---|---|
| `src/claimret.py` | データの読み込み、検索タスクの組み立て、評価（Recall@10、MRR、Acc@1）、埋め込みのキャッシュ |
| `notebooks/02_models.ipynb` | 6モデルの精度の比較（PAWS-X、FLORES-200） |
| `notebooks/03_encode_speed_cpu.ipynb` | 3モデル（LaBSE、BGE-M3、multilingual MiniLM-L12）の、CPUでの埋め込み生成の時間 |

## 2つのタスク

- **PAWS-X**（test、7言語 × 7）：同じ意味の文と、「語彙は似ているが意味が違う文」（ハードネガティブ）を見分けられるか。正解は、英語と、検索語・検索先の両方の言語で、言い換えのラベルが付いている文です。翻訳で言い換えの関係が崩れた疑いのある文は、順位の計算から外しています
- **FLORES-200**（devtest、20言語）：言語が違っても、同じ原文の翻訳を見つけられるか（対訳検索）。低資源の言語で精度がどれだけ落ちるかも見ます

順位は、L2正規化した埋め込みのコサイン類似度で全件を並べて決めます。同点は、正解を下位に数えています。

## 動かし方

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook 02_models.ipynb
```

データは Hugging Face から取得します（PAWS-X：`google-research-datasets/paws-x`、FLORES-200：`mteb/flores`）。埋め込みは `cache/` に、結果は `results/` に保存します。ノートブックの出力は消してあります。

ノートブックの中で触れている `01`（`01_pawsx_labse.ipynb`）は、ここには入れていません。
