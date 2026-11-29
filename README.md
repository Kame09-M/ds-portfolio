# ds-portfolio

寺田優彦（会津大学大学院 コンピュータ理工学研究科 計算社会科学研究室 M1）の、データサイエンス関連の経験をまとめたリポジトリです。

インターンシップ、研究、コンペティションの順に、何に取り組み、どう考え、何が分かったかを書いています。

## アピールポイント

私の強みは、現場と対話して本質的な課題を見極めることです。Sansanでは、名寄せできない企業データについてCSに話を聞き、人手での情報収集が課題だと考え、Webで企業情報を補う仕組みを作りました。

## 内容

| 区分 | 内容 | 場所 |
|---|---|---|
| インターンシップ | 株式会社ヤプリ データサイエンティストインターンシップ（2026年1〜2月） | [internships/yapli](internships/yapli/README.md) |
| | LINEヤフー株式会社 データサイエンティストインターンシップ（2026年8〜9月） | [internships/lineyahoo](internships/lineyahoo/README.md) |
| | Sansan株式会社 データサイエンティストインターンシップ（2026年9〜10月） | [internships/sansan](internships/sansan/README.md) |
| | 富士通株式会社 研究員インターンシップ（2026年10〜11月） | [internships/fujitsu](internships/fujitsu/README.md) |
| 研究 | 現在の研究：分析目的に沿ったLLMの反復統合による言説マップの粒度決定 | [research/current](research/current/README.md) |
| | 学部卒業研究：因果推論を用いた食習慣と健康指標の関係分析 | [research/bachelor](research/bachelor/README.md) |
| コンペティション | Salesforce Viz Rookies 2026（優勝） | [competitions/viz-rookies-2026](competitions/viz-rookies-2026/README.md) |

## 分析コードについて

読んでもらえるコードは、次の場所にあります。

| コード | 内容 | 場所 |
|---|---|---|
| 統合の基準線を公開データで決める | 現在の研究の一部。判断用LLMの6段の採点と、公開データ AFS での基準線の決め方（テスト付き） | [code/merge-threshold](code/merge-threshold/README.md) |
| 多言語の同一Claim検索 | 富士通のインターンシップで行った、公開データでの埋め込みモデルの比較 | [code/claim-retrieval](code/claim-retrieval/README.md) |
| 論文翻訳支援アプリ | 専門用語の説明と要約を備えた、多言語対応の論文翻訳支援アプリ（授業の課題） | [Kame09-M/paper-translator](https://github.com/Kame09-M/paper-translator) |
| Viz Rookies 2026 のデータ加工コード | 予選と本番で使った公的統計の加工、転出超過率の計算、Tableau用データの作成 | [Kame09-M/viz_rookies](https://github.com/Kame09-M/viz_rookies) |

次のものは、コードを載せていません。

- インターンシップ（ヤプリ・LINEヤフー・Sansan）：社内データ・社内システムを扱ったため。ここには、課題の捉え方と進め方だけを書いています
- 現在の研究のうち、共同研究のデータを使う部分：データの公開範囲を確認中のため。手法と評価の設計は [research/current](research/current/README.md) に書いています
- 学部卒業研究：調査データを公開できないため。概要のみです

## 使ってきた技術

- 分析・機械学習：Python（pandas, NumPy, scikit-learn, UMAP, HDBSCAN, leidenalg, EconML, SHAP）、OpenAI API
- データ基盤：dbt Core, BigQuery, SQL
- 可視化：Tableau, Looker Studio
- 開発：Java／Spring Boot, JavaScript／React, Go, PostgreSQL, Docker
- 資格：統計検定 準1級

## 関連リンク

- Tableau Public：<https://public.tableau.com/app/profile/.69456570/vizzes>
- ポートフォリオ：[Kame09-M/portfolio](https://github.com/Kame09-M/portfolio)
