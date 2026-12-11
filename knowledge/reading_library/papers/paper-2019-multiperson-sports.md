---
id: paper-2019-multiperson-sports
type: paper
title: Multi-Person 3D Pose Estimation and Tracking in Sports
year: 2019
authors:
- Lewis Bridgeman
- Marco Volino
- Jean-Yves Guillemaut
- Adrian Hilton
source: https://cvssp-data.eps.surrey.ac.uk/projects/4d/multi_person_3d_pose_sports/
external_ids:
  doi: 10.1109/cvprw.2019.00304
schema_version: 1
author: ai
summaries:
- スポーツの複数カメラ映像で、2D姿勢の視点間対応・三角測量・時間追跡を段階的に行い、複数選手の3D姿勢を推定・追跡する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、スポーツ映像での幾何による対応と3D骨格追跡の先行例として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、スポーツ映像での幾何による対応と3D骨格追跡の先行例として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、スポーツ映像での幾何による対応と3D骨格追跡の先行例として比較したため。'
---

# Multi-Person 3D Pose Estimation and Tracking in Sports

CVSports at CVPR 2019。著者ページのAbstract・方式説明を確認。スポーツにおける幾何による対応と3D骨格追跡の参考だが、対応・三角測量・追跡は段階的に処理する。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
