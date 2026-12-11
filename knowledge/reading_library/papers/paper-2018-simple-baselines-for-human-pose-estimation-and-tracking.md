---
id: paper-2018-simple-baselines-for-human-pose-estimation-and-tracking
type: paper
title: Simple Baselines for Human Pose Estimation and Tracking
schema_version: 1
year: 2018
authors:
- Bin Xiao
- Haiping Wu
- Yichen Wei
source: https://link.springer.com/chapter/10.1007/978-3-030-01231-1_29
external_ids:
  doi: 10.1007/978-3-030-01231-1_29
  arxiv: '1804.06208'
author: ai
summaries:
- バックボーンの出力を転置畳み込みで拡大し、関節ヒートマップを得る2D姿勢推定のベースラインを提案した。動画では姿勢の時間方向の伝播と対応付けを組み合わせた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「2. 2D関節推定」から移行。空間特徴を転置畳み込みで関節ヒートマップに変えるヘッドの原型を読む。'
---
