---
id: paper-2016-v-net-fully-convolutional-neural-networks-for-volumetric-medical-image
type: paper
title: 'V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation'
schema_version: 1
year: 2016
authors:
- Fausto Milletari
- Nassir Navab
- Seyed-Ahmad Ahmadi
source: https://ieeexplore.ieee.org/document/7785132/
external_ids:
  arxiv: '1606.04797'
  doi: 10.1109/3dv.2016.79
author: ai
summaries:
- 3次元 MRI 体積をまとめて処理する全畳み込みモデル V-Net を提案した。前景と背景の画素数の偏りに対し、Dice 係数に基づく損失で前立腺の領域分割を学習した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「2. 学習画像と教師」から移行。点の局在から画素集合の重なりへ進み、領域・線に使う微分可能Diceの分母と教師を確認する。'
---
