---
id: paper-2022-a-convnet-for-the-2020s
type: paper
title: A ConvNet for the 2020s
schema_version: 1
year: 2022
authors:
- Zhuang Liu
- Hanzi Mao
- Chao-Yuan Wu
- Christoph Feichtenhofer
- Trevor Darrell
- Saining Xie
source: https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html
external_ids:
  arxiv: '2201.03545'
author: ai
summaries:
- ResNet に段構成や畳み込みカーネルなどの設計変更を順に加え、ConvNeXt を構成した。画像分類・物体検出・セマンティックセグメンテーションで視覚 Transformer
  と比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。標準のフレーム単位ブロックとpatch化stemを理解する。次にU-Netのスキップがそれらをどうつなぐかを見る。'
---
