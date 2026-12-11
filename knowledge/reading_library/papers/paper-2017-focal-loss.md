---
id: paper-2017-focal-loss
type: paper
title: Focal Loss for Dense Object Detection
schema_version: 1
year: 2017
authors:
- Tsung-Yi Lin
- Priya Goyal
- Ross Girshick
- Kaiming He
- Piotr Dollár
source: https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html
external_ids:
  arxiv: '1708.02002'
  doi: 10.1109/iccv.2017.324
  openalex: W2963351448
author: ai
summaries:
- 分類しやすい例の損失を減衰させ、難しい例に学習を集中させる Focal Loss を提案した。前景と背景の数が大きく偏る一段階物体検出で RetinaNet を評価した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「3. 教師と位置の復号」から移行。正解球が少数画素を占める場合の損失を読む。TrackNetのガウス教師を連続値のBCEに渡す実装へつながる。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「2. 学習画像と教師」から移行。KP損失の難易度重みを理解する。Courtの連続教師への適用は実装式と突き合わせる。'
---
