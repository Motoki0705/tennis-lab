---
id: paper-2022-e2e-spot
type: paper
title: Spotting Temporally Precise, Fine-Grained Events in Video
year: 2022
authors:
- James Hong
- Haotian Zhang
- Michaël Gharbi
- Matthew Fisher
- Kayvon Fatahalian
source: https://link.springer.com/chapter/10.1007/978-3-031-19833-5_3
external_ids:
  doi: 10.1007/978-3-031-19833-5_3
  arxiv: '2207.10213'
schema_version: 1
author: ai
summaries:
- フレーム単位の特徴と時系列予測を用いる E2E-Spot を提案し、硬式テニスの打球・バウンドを含むスポーツの接触時刻を評価した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3138 の起点 F3Set が精密な時刻検出の比較に用いた手法。#2750 で上流候補時刻と詳細分類を別に評価するための根拠。'
---

実験条件・結果・再現範囲と本プロジェクトへの適用は[軸 D のレビュー](../../reports/tennis-vlm-cpt/axis-d-sports-video-review.md#e2e-spot)を参照。
