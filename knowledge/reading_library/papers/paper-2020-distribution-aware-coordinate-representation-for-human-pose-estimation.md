---
id: paper-2020-distribution-aware-coordinate-representation-for-human-pose-estimation
type: paper
title: Distribution-Aware Coordinate Representation for Human Pose Estimation
schema_version: 1
year: 2020
authors:
- Feng Zhang
- Xiatian Zhu
- Hanbin Dai
- Mao Ye
- Ce Zhu
source: https://openaccess.thecvf.com/content_CVPR_2020/html/Zhang_Distribution-Aware_Coordinate_Representation_for_Human_Pose_Estimation_CVPR_2020_paper.html
external_ids:
  doi: 10.1109/cvpr42600.2020.00712
  arxiv: '1910.06278'
author: ai
summaries:
- ヒートマップの近傍分布から格子上のピークをサブピクセル精度で補正し、画像座標に戻す手法を提案した。教師ヒートマップの座標符号化も見直し、姿勢推定で評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「2. 2D関節推定」から移行。ヒートマップから得る位置のサブピクセル補正を押さえる。'
---
