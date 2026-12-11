---
id: paper-2019-centernet-objects-as-points
type: paper
title: Objects as Points
schema_version: 1
year: 2019
authors:
- Xingyi Zhou
- Dequan Wang
- Philipp Krähenbühl
source: https://arxiv.org/abs/1904.07850
external_ids:
  arxiv: '1904.07850'
author: ai
summaries:
- 物体のバウンディングボックスを中心点で表す CenterNet を提案した。ヒートマップで中心を検出し、中心位置でサイズなどの属性を回帰する。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「3. 教師と位置の復号」から移行。局所ピークを候補へ変換する処理を確認する。次のWillert
      1991が補正するのは、この段階で得る格子上のピークである。'
---
