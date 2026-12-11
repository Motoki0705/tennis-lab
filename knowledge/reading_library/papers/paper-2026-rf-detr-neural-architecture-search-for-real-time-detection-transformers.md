---
id: paper-2026-rf-detr-neural-architecture-search-for-real-time-detection-transformers
type: paper
title: 'RF-DETR: Neural Architecture Search for Real-Time Detection Transformers'
schema_version: 1
year: 2026
authors:
- Isaac Robinson
- Peter Robicheaux
- Matvei Popov
- Deva Ramanan
- Neehar Peri
source: https://proceedings.iclr.cc/paper_files/paper/2026/hash/5bed8703db85ab27dc32f6a42f8fbdb6-Abstract-Conference.html
external_ids:
  arxiv: '2511.09554'
author: ai
summaries:
- 対象データに適応した検出 Transformer を、重み共有のアーキテクチャ探索で構成する RF-DETR を提案した。複数の構成を再学習なしで比較し、データセットごとの精度と推論時間の関係を求めた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「1. 人物検出」から移行。DINOv2-Sから人物boxまでをつなぎ、既定DINOと入力解像度、query数、行選択の違いを押さえる。'
---
