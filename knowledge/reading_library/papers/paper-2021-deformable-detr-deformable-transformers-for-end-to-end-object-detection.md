---
id: paper-2021-deformable-detr-deformable-transformers-for-end-to-end-object-detection
type: paper
title: 'Deformable DETR: Deformable Transformers for End-to-End Object Detection'
schema_version: 1
year: 2021
authors:
- Xizhou Zhu
- Weijie Su
- Lewei Lu
- Bin Li
- Xiaogang Wang
- Jifeng Dai
source: https://openreview.net/forum?id=gZ9hCDWe6ke
external_ids:
  arxiv: '2010.04159'
author: ai
summaries:
- 参照点の周辺から少数のサンプルを選ぶ変形可能注意を DETR に導入した。複数解像度の特徴を参照し、COCO での学習の収束と小物体の検出精度を改善した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。参照点と少数サンプルによるピラミッド読出しを確認する。実装ではmHCの空間読出し部分を層ごとに差し替える。'
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「1. 人物検出」から移行。Swinの出力を検出のエンコーダ・デコーダが参照する仕組みを読む。'
---
