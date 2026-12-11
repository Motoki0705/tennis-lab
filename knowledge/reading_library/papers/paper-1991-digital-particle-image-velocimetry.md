---
id: paper-1991-digital-particle-image-velocimetry
type: paper
title: Digital particle image velocimetry
schema_version: 1
year: 1991
authors:
- C. E. Willert
- M. Gharib
source: https://link.springer.com/article/10.1007/BF00190388
external_ids:
  doi: 10.1007/bf00190388
author: ai
summaries:
- 粒子を含む流体の連続画像を小領域ごとに相互相関し、相関ピークのずれから速度場を推定した。ピーク近傍でのサブピクセル推定も扱う。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「3. 教師と位置の復号」から移行。3点の曲線当てはめで格子未満の補正ができる理由を読む。実装では各軸を独立に補正する。'
---
