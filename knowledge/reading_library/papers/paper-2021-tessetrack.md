---
id: paper-2021-tessetrack
type: paper
title: 'TesseTrack: End-to-End Learnable Multi-Person Articulated 3D Pose Tracking'
year: 2021
authors:
- N. Dinesh Reddy
- Laurent Guigues
- Leonid Pishchulin
- Jayan Eledath
- Srinivasa G. Narasimhan
source: https://www.cs.cmu.edu/~ILIM/projects/IM/TesseTrack/
external_ids:
  doi: 10.1109/cvpr46437.2021.01494
schema_version: 1
author: ai
summaries:
- 空間と時間の人物記述子を学習し、複数人物の3D関節姿勢の推定と時間方向の追跡を一体で学習する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、姿勢推定と追跡を共同学習する方式の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、姿勢推定と追跡を共同学習する方式の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、姿勢推定と追跡を共同学習する方式の参考として比較したため。'
---

# TesseTrack: End-to-End Learnable Multi-Person Articulated 3D Pose Tracking

CVPR 2021。原論文Abstractと著者ページのPipelineを確認。人物の時空間記述子を接続する共同学習の参考であり、幾何だけの追跡ではない。今回確認した著者ページで実装配布先は特定できなかった。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
