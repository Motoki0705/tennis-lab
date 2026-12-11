---
id: paper-2017-sgdr-stochastic-gradient-descent-with-warm-restarts
type: paper
title: 'SGDR: Stochastic Gradient Descent with Warm Restarts'
schema_version: 1
year: 2017
authors:
- Ilya Loshchilov
- Frank Hutter
source: https://openreview.net/forum?id=Skq89Scxx
external_ids:
  arxiv: '1608.03983'
author: ai
summaries:
- 余弦曲線で学習率を下げ、所定の時点で学習率を上げて再開する SGDR を提案した。CIFAR などで途中時点の性能を含めて比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。warmup後の余弦減衰を読む。段階間で継ぐ単一曲線と、論文のrestartを区別する。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「6. 学習の共通設定」から移行。その更新ごとの学習率を決めるコサイン曲線へ進む。Courtの線形ウォームアップと更新単位を照合する。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「6. 学習の共通部品」から移行。Loshchilov 2019に与える学習率のコサイン部分を理解する。'
---
