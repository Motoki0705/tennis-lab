---
id: paper-2022-deduplicating-training-data
type: paper
title: Deduplicating Training Data Makes Language Models Better
year: 2022
authors:
- Katherine Lee
- Daphne Ippolito
- Andrew Nystrom
- Chiyuan Zhang
- Douglas Eck
- Chris Callison-Burch
- Nicholas Carlini
source: https://aclanthology.org/2022.acl-long.577/
external_ids:
  arxiv: '2107.06499'
  doi: 10.18653/v1/2022.acl-long.577
schema_version: 1
author: ai
summaries:
- 英語の訓練データの文書近似・長い完全一致部分を検出し、学習・検証間の重複と学習本文の記憶再生の変化を測った。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: 'Issue #3138で、原資料の派生物をsplitに固定し、文書に含まれる部分転載を検出する根拠として参照する。FineWeb2が重複除去の有効性について引用している。'
---

[軸Bの読解メモと適用限界](../../reports/tennis-vlm-cpt/axis-b-web-corpus-review.md#lee-ほかの重複除去研究)
