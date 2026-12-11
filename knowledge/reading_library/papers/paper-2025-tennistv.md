---
id: paper-2025-tennistv
type: paper
title: 'TennisTV: Do Multimodal Large Language Models Understand Tennis Rallies?'
year: 2025
authors:
- Zhongyuan Bao
- Lejun Zhang
source: https://arxiv.org/abs/2509.15602v5
external_ids:
  arxiv: '2509.15602'
schema_version: 1
author: ai
summaries:
- F³Set の打球注釈を基に、硬式テニスの単一打球とラリーの映像 QA を作り、複数の VLM とフレーム抽出条件を比較した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3138 の F3Set に由来する VLM 評価。打球とラリーで必要な時間解像度が異なる例と、派生データの分割依存を記録する。'
---

実験条件・結果・再現範囲と本プロジェクトへの適用は[軸 D のレビュー](../../reports/tennis-vlm-cpt/axis-d-sports-video-review.md#tennistv)を参照。
