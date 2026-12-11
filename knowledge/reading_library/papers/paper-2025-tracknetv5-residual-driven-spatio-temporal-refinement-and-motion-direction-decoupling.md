---
id: paper-2025-tracknetv5-residual-driven-spatio-temporal-refinement-and-motion-direction-decoupling
type: paper
title: 'TrackNetV5: Residual-Driven Spatio-Temporal Refinement and Motion Direction
  Decoupling for Fast Object Tracking'
schema_version: 1
year: 2025
authors:
- Haonan Tang
- Yanjun Chen
- Lezhi Jiang
- Qianfei Li
- Xinyu Guo
source: https://arxiv.org/html/2512.02789v4
external_ids:
  arxiv: '2512.02789'
author: ai
summaries:
- 時刻間の差分を正負に分ける Motion Direction Decoupling と、時空間特徴から粗い軌跡を残差で補うヘッドを組み合わせた。TrackNetV2
  データで遮蔽を含む高速な小物体の追跡を評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。符号付き差分と学習可能な写像を確認する。実装では固定係数と時刻ごとの2chまたは5chを使う。'
---
