---
id: paper-2025-dinov3
type: paper
title: DINOv3
schema_version: 1
year: 2025
authors:
- Oriane Siméoni
- Huy V. Vo
- Maximilian Seitzer
- Federico Baldassarre
- Maxime Oquab
- Cijo Jose
- Vasil Khalidov
- Marc Szafraniec
- Seungeun Yi
- Michaël Ramamonjisoa
- Francisco Massa
- Daniel Haziza
- Luca Wehrstedt
- Jianyuan Wang
- Timothée Darcet
- Théo Moutakanni
- Leonel Sentana
- Claire Roberts
- Andrea Vedaldi
- Jamie Tolan
- John Brandt
- Camille Couprie
- Julien Mairal
- Hervé Jégou
- Patrick Labatut
- Piotr Bojanowski
source: https://arxiv.org/abs/2508.10104
external_ids:
  arxiv: '2508.10104'
author: ai
summaries:
- 大規模な自己教師あり視覚モデル DINOv3 を報告した。長期の訓練中に密な特徴の品質を保つ Gram anchoring を導入し、複数の下流タスクで特徴の転移性能を評価した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。凍結した画像特徴が密なタスクに転用できる理由を読む。Courtが使うのは事前学習済みViTの4段のパッチ特徴。'
---
