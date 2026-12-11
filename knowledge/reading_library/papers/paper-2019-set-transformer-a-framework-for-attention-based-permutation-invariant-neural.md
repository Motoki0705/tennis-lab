---
id: paper-2019-set-transformer-a-framework-for-attention-based-permutation-invariant-neural
type: paper
title: 'Set Transformer: A Framework for Attention-based Permutation-Invariant Neural
  Networks'
schema_version: 1
year: 2019
authors:
- Juho Lee
- Yoonho Lee
- Jungtaek Kim
- Adam Kosiorek
- Seungjin Choi
- Yee Whye Teh
source: https://proceedings.mlr.press/v97/lee19d.html
external_ids:
  arxiv: '1810.00825'
author: ai
summaries:
- 集合要素間の関係を注意で表し、学習可能なシードで集合の特徴を集約する Set Transformer を提案した。誘導点を使って要素数に対する自己注意の計算量を抑えた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。学習seedによる集約に進む。実装の単段・階層のpose
      poolingをDeep Setsの平均と比較する。'
---
