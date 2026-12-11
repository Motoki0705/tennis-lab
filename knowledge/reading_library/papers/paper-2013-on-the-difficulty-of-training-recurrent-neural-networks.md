---
id: paper-2013-on-the-difficulty-of-training-recurrent-neural-networks
type: paper
title: On the difficulty of training recurrent neural networks
schema_version: 1
year: 2013
authors:
- Razvan Pascanu
- Tomas Mikolov
- Yoshua Bengio
source: https://proceedings.mlr.press/v28/pascanu13.html
external_ids:
  arxiv: '1211.5063'
author: ai
summaries:
- 再帰ネットワークにおける勾配の消失と爆発を分析した。爆発の対策として勾配ベクトルのノルムを上限でクリップする手法を提案した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。勾配をノルムで制御する式を読む。可変Tでクリップ前に教師数で正規化する理由と合わせて確認する。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「6. 学習の共通設定」から移行。同じ更新の前段で勾配ノルムがどのように制限されるかを確認する。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「6. 学習の共通部品」から移行。監督トークン数で平均した後に適用する、更新直前のノルム制限を読む。'
---
