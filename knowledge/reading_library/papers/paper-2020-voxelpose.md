---
id: paper-2020-voxelpose
type: paper
title: 'VoxelPose: Towards Multi-Camera 3D Human Pose Estimation in Wild Environment'
year: 2020
authors:
- Hanyue Tu
- Chunyu Wang
- Wenjun Zeng
source: https://arxiv.org/abs/2004.06239v4
external_ids:
  arxiv: '2004.06239'
schema_version: 1
author: ai
summaries:
- 複数視点の2Dヒートマップを3Dボクセル空間へ統合し、人物の3D位置を検出してから各人物の3D関節を推定する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、視点間対応を明示的に解かず3D空間で人物と関節を推定する方式の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、視点間対応を明示的に解かず3D空間で人物と関節を推定する方式の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、視点間対応を明示的に解かず3D空間で人物と関節を推定する方式の参考として比較したため。'
---

# VoxelPose: Towards Multi-Camera 3D Human Pose Estimation in Wild Environment

ECCV 2020。原論文の方式概要・§3–4と公式READMEを確認。3D空間で人物と関節を推定する参考。時間IDを維持する追跡は別に必要となる。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
