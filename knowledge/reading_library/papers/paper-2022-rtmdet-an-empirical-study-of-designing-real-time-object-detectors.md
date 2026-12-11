---
id: paper-2022-rtmdet-an-empirical-study-of-designing-real-time-object-detectors
type: paper
title: 'RTMDet: An Empirical Study of Designing Real-Time Object Detectors'
schema_version: 1
year: 2022
authors:
- Chengqi Lyu
- Wenwei Zhang
- Haian Huang
- Yue Zhou
- Yudong Wang
- Yanyi Liu
- Shilong Zhang
- Kai Chen
source: https://arxiv.org/abs/2212.07784
external_ids:
  arxiv: '2212.07784'
author: ai
summaries:
- バックボーンとネックの容量を揃え、大きなカーネルの depthwise 畳み込みを使う RTMDet を設計した。動的な教師割当で連続値ラベルを使い、実時間検出の精度と速度を評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「2. 2D関節推定」から移行。RTMPose-Xの画像特徴を作るCSPNeXtの由来を読む。'
---
