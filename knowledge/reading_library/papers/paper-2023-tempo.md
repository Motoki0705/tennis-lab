---
id: paper-2023-tempo
type: paper
title: 'TEMPO: Efficient Multi-View Pose Estimation, Tracking, and Forecasting'
year: 2023
authors:
- Rohan Choudhury
- Kris M. Kitani
- László A. Jeni
source: https://arxiv.org/abs/2309.07910v1
external_ids:
  arxiv: '2309.07910'
schema_version: 1
author: ai
summaries:
- 複数視点の特徴を上面図の人物領域にまとめ、再帰的な時間姿勢特徴で3D姿勢推定・Re-IDを使わない追跡・将来姿勢予測を行う研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、学習方式の比較候補として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、学習方式の比較候補として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、学習方式の比較候補として比較したため。'
---

# TEMPO: Efficient Multi-View Pose Estimation, Tracking, and Forecasting

ICCV 2023。原論文§3.2–3.3、Table 1と公式READMEを確認。Re-IDなしの追跡と再帰的な姿勢特徴は新経路の学習候補。追跡は上面図の人物領域に基づき、全関節の3D状態追跡と同一ではない。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
