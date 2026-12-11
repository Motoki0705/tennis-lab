---
id: paper-2019-video-classification-with-channel-separated-convolutional-networks
type: paper
title: Video Classification with Channel-Separated Convolutional Networks
schema_version: 1
year: 2019
authors:
- Du Tran
- Heng Wang
- Lorenzo Torresani
- Matt Feiszli
source: https://arxiv.org/abs/1904.02811
external_ids:
  arxiv: '1904.02811'
author: ai
summaries:
- 3D 畳み込みのチャネル間の相互作用と時空間フィルタリングを分ける CSN を検討した。動画分類で計算量と認識精度に与える影響を分析した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。depthwise 3Dとpointwiseが担う役割を確認する。R(2+1)Dの空間・時間分解との違いも追える。'
---
