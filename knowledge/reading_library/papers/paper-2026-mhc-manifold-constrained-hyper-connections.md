---
id: paper-2026-mhc-manifold-constrained-hyper-connections
type: paper
title: 'mHC: Manifold-Constrained Hyper-Connections'
schema_version: 1
year: 2026
authors:
- Zhenda Xie
- Yixuan Wei
- Huanqi Cao
- Chenggang Zhao
- Chengqi Deng
- Jiashi Li
- Damai Dai
- Huazuo Gao
- Jiang Chang
- Kuai Yu
- Liang Zhao
- Shangyan Zhou
- Zhean Xu
- Zhengyan Zhang
- Wangding Zeng
- Shengding Hu
- Yuqing Wang
- Jingyang Yuan
- Lean Wang
- Wenfeng Liang
source: https://proceedings.mlr.press/v306/xie26aa.html
external_ids:
  arxiv: '2512.24880'
author: ai
summaries:
- 複数の残差ストリームを混合する Hyper-Connections で、混合行列を二重確率行列へ制約する mHC を提案した。恒等写像の性質を保ち、大規模モデルの訓練安定性を検証した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。残差ストリーム間の読み出しと書き戻しを読む。球モデルはattentionとFFNを一つの時間区間として包む。'
---
