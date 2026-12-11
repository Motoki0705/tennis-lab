---
id: paper-2021-vision-transformers-for-dense-prediction
type: paper
title: Vision Transformers for Dense Prediction
schema_version: 1
year: 2021
authors:
- René Ranftl
- Alexey Bochkovskiy
- Vladlen Koltun
source: https://openaccess.thecvf.com/content/ICCV2021/html/Ranftl_Vision_Transformers_for_Dense_Prediction_ICCV_2021_paper.html
external_ids:
  doi: 10.1109/iccv48922.2021.01196
  arxiv: '2103.13413'
author: ai
summaries:
- ViT の複数層から得たトークンを異なる解像度の画像状特徴に組み直し、畳み込みデコーダで段階的に融合する DPT を提案した。単眼深度推定とセマンティックセグメンテーションで評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。多解像度の特徴を密な出力に融合する部分を読む。本実装の入力はCNNピラミッドで、後のhybridは最下層だけを時間queryで条件付ける。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。4段のTransformer特徴をスケール別に再配置し、深い段から融合する設計を読む。Courtでは最深段に追加Transformerの特徴を渡す。
      [DPT](https://arxiv.org/abs/2103.13413)'
---
