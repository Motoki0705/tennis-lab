---
id: paper-2021-voxeltrack-human
type: paper
title: 'VoxelTrack: Multi-Person 3D Human Pose Estimation and Tracking in the Wild'
year: 2021
authors:
- Yifu Zhang
- Chunyu Wang
- Xinggang Wang
- Wenyu Liu
- Wenjun Zeng
source: https://arxiv.org/abs/2108.02452v1
external_ids:
  arxiv: '2108.02452'
schema_version: 1
author: ai
summaries:
- 複数視点を3Dボクセルに統合して3D姿勢を推定し、Re-ID特徴を併用して人物を時間方向に追跡する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、外観Re-IDに依存する3D追跡の対照方式として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、外観Re-IDに依存する3D追跡の対照方式として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、外観Re-IDに依存する3D追跡の対照方式として比較したため。'
---

# VoxelTrack: Multi-Person 3D Human Pose Estimation and Tracking in the Wild

2021年のarXiv v1を参照。原論文Abstract・§III-C・§IVの方式記述を確認。3D追跡にRe-ID特徴を利用するため、外観不要な新経路の直接の採用候補ではなく対照方式とする。同名のLiDAR物体追跡研究とは別である。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
