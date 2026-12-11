---
id: paper-2020-4d-association
type: paper
title: 4D Association Graph for Realtime Multi-person Motion Capture Using Multiple
  Video Cameras
year: 2020
authors:
- Yuxiang Zhang
- Liang An
- Tao Yu
- Xiu Li
- Kun Li
- Yebin Liu
source: https://arxiv.org/abs/2002.12625v1
external_ids:
  arxiv: '2002.12625'
schema_version: 1
author: ai
summaries:
- 視点間の2D関節候補・PAFと過去フレームの3D骨格を一つの4D対応グラフで同時に解き、複数人物の3D骨格をリアルタイムに推定・追跡する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、幾何方式の参考とする中心候補として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、幾何方式の参考とする中心候補として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、幾何方式の参考とする中心候補として比較したため。'
---

# 4D Association Graph for Realtime Multi-person Motion Capture Using Multiple Video Cameras

CVPR 2020。原論文§3–5を確認。PAFを含む関節候補と過去の3D骨格を共同で扱う幾何方式の参考。§5.3の再登場は新規人物扱いであり、長期再識別を解く手法とは扱わない。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
