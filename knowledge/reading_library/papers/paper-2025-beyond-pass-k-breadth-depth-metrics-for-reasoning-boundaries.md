---
id: paper-2025-beyond-pass-k-breadth-depth-metrics-for-reasoning-boundaries
type: paper
title: 'Beyond Pass@k: Breadth-Depth Metrics for Reasoning Boundaries'
schema_version: 1
year: 2025
authors:
- Marius Dragoi
- Ioana Pintilie
- Florin Gogianu
- Florin Brad
source: https://arxiv.org/abs/2510.08325
external_ids:
  arxiv: '2510.08325'
author: ai
summaries:
- 離散的な回答集合では試行数が多いと偶然の正解も拾うため、正解率が閾値以上の問題割合を測る Cover@τ を提案した。閾値を変え、複数の強化学習手法の順位の変化を調べた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「7. SFT・RLの評価指標」から移行。A1のようにラベルの種類が少ない課題では、大きなkのpass@kが偶然の的中を数える。正答率の閾値τを明示して数え直す指標を読む。'
---
