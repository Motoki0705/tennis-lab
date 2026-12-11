---
id: paper-2019-root-mean-square-layer-normalization
type: paper
title: Root Mean Square Layer Normalization
schema_version: 1
year: 2019
authors:
- Biao Zhang
- Rico Sennrich
source: https://proceedings.neurips.cc/paper_files/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html
external_ids:
  arxiv: '1910.07467'
author: ai
summaries:
- 入力の二乗平均平方根でスケールを正規化する RMSNorm を提案した。平均を引く過程を省いた場合の計算時間とタスク性能を比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。DINOv3の後のTransformerで、注意とFFNの直前にどの統計で正規化するかを確認する。'
---
