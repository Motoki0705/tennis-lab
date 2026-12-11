---
id: paper-2023-unified-multiview-tracking
type: paper
title: A Unified Multi-view Multi-person Tracking Framework
year: 2023
authors:
- Fan Yang
- Shigeyuki Odashima
- Sosuke Yamao
- Hiroaki Fujimoto
- Shoichi Masui
- Shan Jiang
source: https://arxiv.org/abs/2302.03820v1
external_ids:
  arxiv: '2302.03820'
schema_version: 1
author: ai
summaries:
- 各視点の2D trackletを入力に、時間窓内で視点間の対応と時間方向の追跡を統一的に解く複数視点・複数人物追跡の枠組み。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、時間窓と視点を共同で使う追跡の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、時間窓と視点を共同で使う追跡の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、時間窓と視点を共同で使う追跡の参考として比較したため。'
---

# A Unified Multi-view Multi-person Tracking Framework

2023年のarXiv v1を参照。原論文§2–3と外観有無の比較記述を確認。時間窓・視点の共同利用は参考になるが、2D trackletを入力にするため、3D主体の追跡とは区別する。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
