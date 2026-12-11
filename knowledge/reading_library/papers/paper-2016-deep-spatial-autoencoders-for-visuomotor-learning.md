---
id: paper-2016-deep-spatial-autoencoders-for-visuomotor-learning
type: paper
title: Deep Spatial Autoencoders for Visuomotor Learning
schema_version: 1
year: 2016
authors:
- Chelsea Finn
- Xin Yu Tan
- Yan Duan
- Trevor Darrell
- Sergey Levine
- Pieter Abbeel
source: https://ieeexplore.ieee.org/document/7487173/
external_ids:
  doi: 10.1109/icra.2016.7487173
  arxiv: '1509.06113'
author: ai
summaries:
- 空間 softmax と座標の期待値で画像から一連の特徴点を取り出すオートエンコーダを用いた。得られた座標をロボットの視覚運動制御に使った。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「2. 学習画像と教師」から移行。補助学習でのみ、密なKPを座標期待値へ戻す経路を理解する。次のHuberが受ける座標残差につながる。'
---
