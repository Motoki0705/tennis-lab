---
id: paper-2017-accurate-large-minibatch-sgd-training-imagenet-in-1-hour
type: paper
title: 'Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour'
schema_version: 1
year: 2017
authors:
- Priya Goyal
- Piotr Dollár
- Ross Girshick
- Pieter Noordhuis
- Lukasz Wesolowski
- Aapo Kyrola
- Andrew Tulloch
- Yangqing Jia
- Kaiming He
source: https://arxiv.org/abs/1706.02677
external_ids:
  arxiv: '1706.02677'
author: ai
summaries:
- 同期 SGD のバッチを拡大するため、バッチサイズに比例した学習率と学習初期のウォームアップを用いた。ImageNet の大規模分散学習で収束と精度を検証した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。初期の線形warmupを確認する。MDDの各レシピで開始LRと更新数が独立した設定になっている。'
---
