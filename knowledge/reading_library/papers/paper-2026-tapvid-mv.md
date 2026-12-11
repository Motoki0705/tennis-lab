---
id: paper-2026-tapvid-mv
type: paper
title: 'TAPVid-MV: A Benchmark for Tracking Any Point in 3D Across Multiple Views'
year: 2026
authors:
- Skanda Koppula
- Frano Rajic
- Abdullah Faiz Ur Rahman
- Yi Yang
- Ignacio Rocco
- Jeet Thakwani
- Rishabh Kabra
- Andrew Zisserman
- Joao Carreira
- Siyu Tang
- Carl Doersch
- Gabriel Brostow
source: https://arxiv.org/abs/2609.01899v2
external_ids:
  arxiv: '2609.01899'
schema_version: 1
author: ai
summaries:
- 複数視点にわたる任意点の3D追跡を評価するベンチマーク。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、幾何復元と対応の評価を分離する根拠として参照したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、幾何復元と対応の評価を分離する根拠として参照したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、幾何復元と対応の評価を分離する根拠として参照したため。'
---

# TAPVid-MV: A Benchmark for Tracking Any Point in 3D Across Multiple Views

2026年のarXiv v2のAbstractを確認。幾何復元と対応の評価を分離する根拠として参照する。任意点のbenchmarkであり、人物ID・骨格の評価を置き換えるものではない。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
