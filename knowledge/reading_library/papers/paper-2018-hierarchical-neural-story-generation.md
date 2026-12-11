---
id: paper-2018-hierarchical-neural-story-generation
type: paper
title: Hierarchical Neural Story Generation
schema_version: 1
year: 2018
authors:
- Angela Fan
- Mike Lewis
- Yann Dauphin
source: https://aclanthology.org/P18-1082/
external_ids:
  doi: 10.18653/v1/p18-1082
author: ai
summaries:
- 文章の前提を生成してから物語本編を生成する階層的なモデルを構築した。人間が投稿したプロンプトと物語を収集し、生成文の関連性や多様性を人手評価などで調べた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「5. 制約付き生成と配信」から移行。出力分布から候補を個数で制限する考え方を確認する。'
---
