---
id: paper-1981-random-sample-consensus
type: paper
title: Random sample consensus
schema_version: 1
year: 1981
authors:
- Martin A. Fischler
- Robert C. Bolles
source: https://dl.acm.org/doi/10.1145/358669.358692
external_ids:
  doi: 10.1145/358669.358692
author: ai
summaries:
- 少数の観測からモデルを仮定し、整合する観測の集合で仮説を評価する RANSAC を提案した。外れ値を含むデータの当てはめと、既知ランドマークからの撮影位置の推定を扱った。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「3. 単画像のコート登録」から移行。最小標本、仮説、コンセンサスの基本を読む。Courtでは教師HとRGB塗線の直線当てはめにも現れる。'
---
