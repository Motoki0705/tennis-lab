---
id: paper-2017-deep-sets
type: paper
title: Deep Sets
schema_version: 1
year: 2017
authors:
- Manzil Zaheer
- Satwik Kottur
- Siamak Ravanbakhsh
- Barnabas Poczos
- Russ R. Salakhutdinov
- Alexander Smola
source: https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html
external_ids:
  arxiv: '1703.06114'
author: ai
summaries:
- 要素ごとの共有変換と和による集合表現を導き、入力の順序を変えても出力が変わらないモデルを設計した。統計量の推定や点群分類で検証した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。順序に依存しない集合の基本を読み、人物ごとの特徴を平均するpose対照を理解する。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「2. 接触候補と時刻照合」から移行。Expressive Body Capture・Zhou 2019の選手特徴を共有変換と和でボール側に統合する構造を理解する。'
---
