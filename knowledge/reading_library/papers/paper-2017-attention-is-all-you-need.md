---
id: paper-2017-attention-is-all-you-need
type: paper
title: Attention Is All You Need
schema_version: 1
year: 2017
authors:
- Ashish Vaswani
- Noam Shazeer
- Niki Parmar
- Jakob Uszkoreit
- Llion Jones
- Aidan N. Gomez
- Łukasz Kaiser
- Illia Polosukhin
source: https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html
external_ids:
  arxiv: '1706.03762'
author: ai
summaries:
- 自己注意・交差注意を中心に構成するエンコーダとデコーダである Transformer を提案した。機械翻訳で精度と訓練の並列性を評価した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。cross-attentionとself-attentionの計算を確認する。後のquery系が空間と時間を分ける前提になる。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。多頭注意と位置ごとのFFNを確認する。Courtの追加Transformerでは、この骨格に後続の位置表現と正規化が入る。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「2. 接触候補と時刻照合」から移行。固定上流trunkの自己注意を読む。'
---
