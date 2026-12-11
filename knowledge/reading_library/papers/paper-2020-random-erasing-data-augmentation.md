---
id: paper-2020-random-erasing-data-augmentation
type: paper
title: Random Erasing Data Augmentation
schema_version: 1
year: 2020
authors:
- Zhun Zhong
- Liang Zheng
- Guoliang Kang
- Shaozi Li
- Yi Yang
source: https://ojs.aaai.org/index.php/AAAI/article/view/7000
external_ids:
  doi: 10.1609/aaai.v34i07.7000
  arxiv: '1708.04896'
author: ai
summaries:
- 訓練画像のランダムな矩形領域の画素を書き換える Random Erasing を提案した。大きさや形状の異なる遮蔽を作り、分類・検出・人物再同定で評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。塗り替えによる遮蔽拡張を読む。動く矩形を使うMDD学習とstress評価の前提が分かる。'
---
