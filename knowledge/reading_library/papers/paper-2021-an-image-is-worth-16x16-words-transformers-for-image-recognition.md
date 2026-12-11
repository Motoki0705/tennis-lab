---
id: paper-2021-an-image-is-worth-16x16-words-transformers-for-image-recognition
type: paper
title: 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale'
schema_version: 1
year: 2021
authors:
- Alexey Dosovitskiy
- Lucas Beyer
- Alexander Kolesnikov
- Dirk Weissenborn
- Xiaohua Zhai
- Thomas Unterthiner
- Mostafa Dehghani
- Matthias Minderer
- Georg Heigold
- Sylvain Gelly
- Jakob Uszkoreit
- Neil Houlsby
source: https://openreview.net/forum?id=YicbFdNTTy
external_ids:
  arxiv: '2010.11929'
author: ai
summaries:
- 画像を固定サイズのパッチに分け、パッチ埋め込みの列を Transformer に入力する Vision Transformer を提案した。事前学習データの規模と分類タスクへの転移を検証した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。パッチ列に先頭トークンを加える読み出しに注目する。Courtの姿勢トークンが画像全体を集約する経路につながる。'
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「2. 2D関節推定」から移行。既定姿勢モデルが人物cropから空間特徴を得るViTの原型を読む。'
---
