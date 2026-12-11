---
id: paper-2020-glu-variants-improve-transformer
type: paper
title: GLU Variants Improve Transformer
schema_version: 1
year: 2020
authors:
- Noam Shazeer
source: https://arxiv.org/abs/2002.05202
external_ids:
  arxiv: '2002.05202'
author: ai
summaries:
- Transformer の FFN で、二つの線形射影の片方に活性化をかけて要素積を取る GLU の変種を比較した。GELU や Swish をゲートに使う構成を含めて評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。深いquery系のFFNを読む。mHCでも時間attentionの後に同じゲート付き変換を置く。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。正規化後のFFNで使うSiLUゲートと要素積を追う。'
---
