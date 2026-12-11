---
id: paper-2024-roformer-enhanced-transformer-with-rotary-position-embedding
type: paper
title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding'
schema_version: 1
year: 2024
authors:
- Jianlin Su
- Yu Lu
- Shengfeng Pan
- Ahmed Murtadha
- Bo Wen
- Yunfeng Liu
source: https://www.sciencedirect.com/science/article/abs/pii/S0925231223011864
external_ids:
  doi: 10.1016/j.neucom.2023.127063
  arxiv: '2104.09864'
author: ai
summaries:
- 位置に応じてクエリとキーを回転させ、内積が相対位置に依存する Rotary Position Embedding を導入した。RoFormer を用いて長文分類などで検証した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「2. 時間融合と出力ヘッド」から移行。QとKに回転を掛ける式を確認する。実装で離散位置を実PTS秒へ変更した箇所を読めるようになる。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。Q・Kの回転が相対位置を内積へ反映する仕組みを押さえ、画像格子で回す座標へ進む。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「2. 接触候補と時刻照合」から移行。Attention Is All You Needの注意に元フレーム順を伝える位置表現を確認する。'
---
