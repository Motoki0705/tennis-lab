---
id: paper-2018-group-normalization
type: paper
title: Group Normalization
schema_version: 1
year: 2018
authors:
- Yuxin Wu
- Kaiming He
source: https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Yuxin_Wu_Group_Normalization_ECCV_2018_paper.php
external_ids:
  doi: 10.1007/978-3-030-01261-8_1
  arxiv: '1803.08494'
author: ai
summaries:
- チャネルをグループに分け、サンプルごとに各グループの平均と分散で正規化する Group Normalization を提案した。小さいバッチを使う画像認識・検出・動画タスクで評価した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。統計を取る軸を確認し、実装で各フレームを独立に正規化する意味を読む。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。残差ヘッドとDPT射影がサンプル内で使う正規化を確認する。'
---
