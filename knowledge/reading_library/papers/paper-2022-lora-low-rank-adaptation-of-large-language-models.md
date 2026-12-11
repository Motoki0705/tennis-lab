---
id: paper-2022-lora-low-rank-adaptation-of-large-language-models
type: paper
title: 'LoRA: Low-Rank Adaptation of Large Language Models'
schema_version: 1
year: 2022
authors:
- Edward J. Hu
- Yelong Shen
- Phillip Wallis
- Zeyuan Allen-Zhu
- Yuanzhi Li
- Shean Wang
- Lu Wang
- Weizhu Chen
source: https://openreview.net/forum?id=nZeVKeeFYf9
external_ids:
  arxiv: '2106.09685'
author: ai
summaries:
- 事前学習済み重みを固定し、重みの更新を低ランク行列の積で表す LoRA を提案した。更新パラメータを減らした場合の言語モデルの適応性能を比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「6. 学習の共通設定」から移行。最初に比較実験でDINOv3のどの重みが学習可能かを確認する。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「3. 教師データとモデル適応」から移行。ローカルA1トレーナーの中心となる低ランク更新を読む。その後のRL済みadapterの配信にもつながる。'
---
