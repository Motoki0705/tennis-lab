---
id: paper-2021-mvp
type: paper
title: Direct Multi-view Multi-person 3D Pose Estimation
year: 2021
authors:
- Tao Wang
- Jianfeng Zhang
- Yujun Cai
- Shuicheng Yan
- Jiashi Feng
source: https://arxiv.org/abs/2111.04076v2
external_ids:
  arxiv: '2111.04076'
schema_version: 1
author: ai
summaries:
- 人物・関節のqueryを持つTransformerで、複数視点画像から複数人物の3D姿勢を直接回帰する研究。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、人物・関節queryによる同時回帰方式の参考として比較したため。'
  person_tracking:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、人物・関節queryによる同時回帰方式の参考として比較したため。'
  player_association:
  - author: ai
    reason: '#1739（人物対応・姿勢復元・追跡を3D主体で行う新経路）の設計に向けた先行研究調査（PR #1737）で、人物・関節queryによる同時回帰方式の参考として比較したため。'
---

# Direct Multi-view Multi-person 3D Pose Estimation

NeurIPS 2021。原論文の方式概要・§3と公式READMEを確認。人物・関節queryによる同時回帰の参考。原方式は時間ID追跡を主対象とせず、公開Shelf/Campus手順は擬似3D教師を使う。

本プロジェクトでは未再現。適用仮説・比較・評価案は[人物対応と3D追跡の調査レポート](../../reports/multiview-3d-player-tracking-survey.md)を正本とする。確認日: 2026-11-08。
