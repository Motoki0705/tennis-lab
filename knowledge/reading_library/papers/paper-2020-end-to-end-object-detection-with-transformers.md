---
id: paper-2020-end-to-end-object-detection-with-transformers
type: paper
title: End-to-End Object Detection with Transformers
schema_version: 1
year: 2020
authors:
- Nicolas Carion
- Francisco Massa
- Gabriel Synnaeve
- Nicolas Usunier
- Alexander Kirillov
- Sergey Zagoruyko
source: https://link.springer.com/chapter/10.1007/978-3-030-58452-8_13
external_ids:
  doi: 10.1007/978-3-030-58452-8_13
  arxiv: '2005.12872'
author: ai
summaries:
- 物体検出を集合予測とし、学習可能なクエリと正解物体の二部マッチングで出力の重複を抑える DETR を提案した。COCO の物体検出とパノプティックセグメンテーションで評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。学習queryによる検出を読む。球の直接座標回帰で、queryの役割と教師との対応がどう簡略化されるかを確認する。'
---
