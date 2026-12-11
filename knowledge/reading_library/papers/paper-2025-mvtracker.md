---
id: paper-2025-mvtracker
type: paper
title: Multi-View 3D Point Tracking
year: 2025
authors:
- Frano Rajič
- Haofei Xu
- Marko Mihajlovic
- Siyuan Li
- Irem Demir
- Emircan Gündoğdu
- Lei Ke
- Sergey Prokudin
- Marc Pollefeys
- Siyu Tang
source: https://arxiv.org/abs/2508.21060
external_ids:
  arxiv: '2508.21060'
schema_version: 1
author: ai
summaries:
- 複数視点の映像と深度から任意の点の3D軌跡を視点をまたいで追跡する、データ駆動の手法。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、任意点の3D時間対応の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、任意点の3D時間対応の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、任意点の3D時間対応の参考として比較したため。'
---

# Multi-View 3D Point Tracking

ICCV 2025。原論文Abstractと著者ページのMethod・入力深度の説明を確認。任意点の3D時間対応の参考。深度入力と点の初期化を必要とし、人物の発見・骨格への意味付けは別途必要。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
