---
id: paper-2026-tennisvar
type: paper
title: 'TennisVAR: A Stroke-Evidence-Grounded Multimodal Large Language Model for
  Tactical Reasoning in Tennis Videos'
year: 2026
authors:
- Yifan Mei
- Qingling Shi
- Changli Wu
- Jiayuan Rao
- Jiayi Ji
- Liujuan Cao
source: https://arxiv.org/abs/2608.12920v1
external_ids:
  arxiv: '2608.12920'
schema_version: 1
author: ai
summaries:
- F³Set を基に出典打球を明示した戦術 QA の TRACE を構築し、接触を中心に映像とボール軌道から抽出したイベントを VLM の回答根拠に用いた。
registrations:
- source: legacy_migration
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3138 の F3Set 派生研究。生成説明を支持する打球と時刻を正解文とは独立に監査する設計を検討する。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「4. 複視点QAと評価」から移行。TRACEの細粒度打球とTennisVARのイベント間関係を読む。短窓の回答をラリー内の根拠へ広げる際の直接の先行手法。'
---

実験条件・結果・再現範囲と本プロジェクトへの適用は[軸 D のレビュー](../../reports/tennis-vlm-cpt/axis-d-sports-video-review.md#tennisvar)を参照。
