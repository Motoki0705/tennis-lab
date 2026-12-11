---
id: paper-2018-a-closer-look-at-spatiotemporal-convolutions-for-action-recognition
type: paper
title: A Closer Look at Spatiotemporal Convolutions for Action Recognition
schema_version: 1
year: 2018
authors:
- Du Tran
- Heng Wang
- Lorenzo Torresani
- Jamie Ray
- Yann LeCun
- Manohar Paluri
source: https://openaccess.thecvf.com/content_cvpr_2018/html/Tran_A_Closer_Look_CVPR_2018_paper.html
external_ids:
  doi: 10.1109/cvpr.2018.00675
  arxiv: '1711.11248'
author: ai
summaries:
- 動画認識で用いる時空間畳み込みを残差ネットワーク上で比較した。3D 畳み込みを空間演算と時間演算に分ける R(2+1)D で分類精度を改善した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。空間の後に時間を混合する理由を読む。標準経路とMDD
      factorized版が共有する設計である。'
---
