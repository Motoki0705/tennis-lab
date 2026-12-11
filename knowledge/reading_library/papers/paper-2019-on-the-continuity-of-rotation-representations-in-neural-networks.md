---
id: paper-2019-on-the-continuity-of-rotation-representations-in-neural-networks
type: paper
title: On the Continuity of Rotation Representations in Neural Networks
schema_version: 1
year: 2019
authors:
- Yi Zhou
- Connelly Barnes
- Jingwan Lu
- Jimei Yang
- Hao Li
source: https://openaccess.thecvf.com/content_CVPR_2019/html/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.html
external_ids:
  doi: 10.1109/cvpr.2019.00589
  arxiv: '1812.07035'
author: ai
summaries:
- 3次元回転をニューラルネットワークで学習するための連続表現を分析した。4次元以下の実ユークリッド空間での不連続性を示し、5次元と6次元の連続表現を導いた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。姿勢ヘッドが返す6値を、連続な表現と直交化で回転へ戻す仕組みを確認する。
      [6D回転表現](https://arxiv.org/abs/1812.07035)'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「2. 接触候補と時刻照合」から移行。Expressive Body Captureの関節姿勢を時系列モデルに渡す6次元表現を読む。'
---
