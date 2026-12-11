---
id: paper-2016-deep-residual-learning-for-image-recognition
type: paper
title: Deep Residual Learning for Image Recognition
schema_version: 1
year: 2016
authors:
- Kaiming He
- Xiangyu Zhang
- Shaoqing Ren
- Jian Sun
source: https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html
external_ids:
  doi: 10.1109/cvpr.2016.90
  arxiv: '1512.03385'
author: ai
summaries:
- 入力への残差を学習するブロックで深い画像認識モデルの最適化を改善した。層数を増やした残差ネットワークを ImageNet などで評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。残差CNNの基本を押さえる。後のConvNeXt系と比較するとき、残差接続と空間ブロックの設計を区別できる。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。DPTの共有特徴から各密ヘッドへ分岐した後の、恒等ショートカットの役割を確認する。'
---
