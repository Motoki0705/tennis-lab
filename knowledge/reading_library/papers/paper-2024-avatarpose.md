---
id: paper-2024-avatarpose
type: paper
title: 'AvatarPose: Avatar-guided 3D Pose Estimation of Close Human Interaction from
  Sparse Multi-view Videos'
year: 2024
authors:
- Feichi Lu
- Zijian Dong
- Jie Song
- Otmar Hilliges
source: https://eth-ait.github.io/AvatarPose/assets/paper.pdf
external_ids:
  arxiv: '2408.02110'
schema_version: 1
author: ai
summaries:
- 人物ごとに再構成したアバターを使い、疎な複数視点動画から近接する複数人物の3D姿勢を改善する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、人物別モデルによる姿勢改善の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、人物別モデルによる姿勢改善の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、人物別モデルによる姿勢改善の参考として比較したため。'
---

# AvatarPose: Avatar-guided 3D Pose Estimation of Close Human Interaction from Sparse Multi-view Videos

ECCV 2024。著者ページと原論文§3.2を確認。人物別avatarによる姿勢改善の参考だが、既存推定器の初期3D姿勢を使う。人物の初期発見・ID追跡の代替としては扱わない。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
