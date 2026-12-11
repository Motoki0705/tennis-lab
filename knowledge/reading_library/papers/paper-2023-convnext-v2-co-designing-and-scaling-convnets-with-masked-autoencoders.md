---
id: paper-2023-convnext-v2-co-designing-and-scaling-convnets-with-masked-autoencoders
type: paper
title: 'ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders'
schema_version: 1
year: 2023
authors:
- Sanghyun Woo
- Shoubhik Debnath
- Ronghang Hu
- Xinlei Chen
- Zhuang Liu
- In So Kweon
- Saining Xie
source: https://openaccess.thecvf.com/content/CVPR2023/html/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.html
external_ids:
  arxiv: '2301.00808'
author: ai
summaries:
- ConvNeXt に適した全畳み込み型のマスク付き自己符号化を設計した。チャネル間の応答の競合を促す Global Response Normalization
  を導入し、事前学習と下流タスクを評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。GRNとConvNeXt V2ブロックを見る。5ch
      DPT/query/hybridへの移行時に変わる空間側の部品が分かる。'
---
