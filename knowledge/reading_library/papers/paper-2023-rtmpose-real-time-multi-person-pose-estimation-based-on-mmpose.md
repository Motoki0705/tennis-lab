---
id: paper-2023-rtmpose-real-time-multi-person-pose-estimation-based-on-mmpose
type: paper
title: 'RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose'
schema_version: 1
year: 2023
authors:
- Tao Jiang
- Peng Lu
- Li Zhang
- Ningsheng Ma
- Rui Han
- Chengqi Lyu
- Yining Li
- Kai Chen
source: https://arxiv.org/abs/2303.07399
external_ids:
  arxiv: '2303.07399'
author: ai
summaries:
- MMPose を基に、入力解像度・座標分類・学習条件・配備時の処理を比較し、RTMPose を設計した。複数人の2D関節推定について精度と推論速度を報告した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「2. 2D関節推定」から移行。CSPNeXt・GAU・座標分類をまとめた姿勢推定器を読み、ViTPose-Hとの観測スコアの違いを確認する。'
---
