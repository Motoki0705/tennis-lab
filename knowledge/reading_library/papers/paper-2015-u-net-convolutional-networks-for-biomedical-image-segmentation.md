---
id: paper-2015-u-net-convolutional-networks-for-biomedical-image-segmentation
type: paper
title: 'U-Net: Convolutional Networks for Biomedical Image Segmentation'
schema_version: 1
year: 2015
authors:
- Olaf Ronneberger
- Philipp Fischer
- Thomas Brox
source: https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28
external_ids:
  doi: 10.1007/978-3-319-24574-4_28
  arxiv: '1505.04597'
author: ai
summaries:
- 縮小経路の高解像度特徴をスキップ接続で拡大経路に渡し、局所化と文脈を両立させる U-Net を提案した。注釈画像が少ない生体画像のセグメンテーションで評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。解像度を戻すスキップの原理を読む。実装の空間・時空間の二種類のスキップに対応づける。'
---
