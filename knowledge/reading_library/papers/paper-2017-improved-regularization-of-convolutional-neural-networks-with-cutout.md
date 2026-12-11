---
id: paper-2017-improved-regularization-of-convolutional-neural-networks-with-cutout
type: paper
title: Improved Regularization of Convolutional Neural Networks with Cutout
schema_version: 1
year: 2017
authors:
- Terrance DeVries
- Graham W. Taylor
source: https://arxiv.org/abs/1708.04552
external_ids:
  arxiv: '1708.04552'
author: ai
summaries:
- 訓練画像のランダムな正方形領域をマスクする Cutout を提案した。画像分類で、領域遮蔽を使った入力の正則化と既存拡張との併用を評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。ゼロで消去する拡張の基本を押さえる。標準学習では球周辺を狙う設定へ変えている。'
---
