---
id: paper-2022-faster-voxelpose
type: paper
title: 'Faster VoxelPose: Real-time 3D Human Pose Estimation by Orthographic Projection'
year: 2022
authors:
- Hang Ye
- Wentao Zhu
- Chunyu Wang
- Rujie Wu
- Yizhou Wang
source: https://arxiv.org/abs/2207.10955v1
external_ids:
  arxiv: '2207.10955'
schema_version: 1
author: ai
summaries:
- 3Dボクセル特徴を3つの直交平面へ投影して計算量を減らし、複数視点3D姿勢推定をリアルタイム化した研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、ボクセル方式の計算量削減の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、ボクセル方式の計算量削減の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、ボクセル方式の計算量削減の参考として比較したため。'
---

# Faster VoxelPose: Real-time 3D Human Pose Estimation by Orthographic Projection

ECCV 2022。原論文の方式概要・§3と公式READMEを確認。3平面投影による計算量削減の参考。公開実装は論文からHDNのoffset branchを除去したと説明されており、再現時は区別する。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
