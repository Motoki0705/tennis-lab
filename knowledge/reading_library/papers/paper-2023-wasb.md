---
id: paper-2023-wasb
type: paper
title: Widely Applicable Strong Baseline for Sports Ball Detection and Tracking
year: 2023
authors:
- Shuhei Tarashima
- Muhammad Abdul Haq
- Yushan Wang
- Norio Tagawa
source: https://arxiv.org/html/2311.05237v1
external_ids:
  arxiv: '2311.05237'
schema_version: 1
author: ai
summaries:
- 本研究では、多様なスポーツ種目に汎用的に適用可能なスポーツボール検出・追跡手法であるWASB（Widely Applicable Strong Baseline）を提案している。HRNetベースの高解像度特徴抽出、ハードサンプルマイニング（HLSM）と実数値正解マップを用いた位置認識型学習、および時間的一貫性を考慮した推論手法を組み合わせることで精度を向上させている。既存の3データセット（一部再アノテーション）と新たに導入した2データセットを含む計5種目のデータセットで比較実験を行い、再実装した6つの既存SOTA手法すべてを大幅に上回る性能を示した。
registrations:
- source: legacy_migration
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: 探索 search-wasb-comparison-depth2（起点 cite-baef928f0aefd5a6、指定役割 comparison、最大深さ
      2）から採録。 起点論文として指定された一次資料を確認。
  - author: ai
    reason: '#3914 の ball_detection タブ「4. 時系列処理と採点」から移行。複数窓の候補、ヒートマップの重心、時間整合性を組み合わせる先行例として読む。現行の最大点・局所線形棄却・候補recallの各段階と比較できる。'
---
