---
id: paper-2019-decoupled-weight-decay-regularization
type: paper
title: Decoupled Weight Decay Regularization
schema_version: 1
year: 2019
authors:
- Ilya Loshchilov
- Frank Hutter
source: https://openreview.net/forum?id=Bkg6RiCqY7
external_ids:
  arxiv: '1711.05101'
author: ai
summaries:
- Adam の損失勾配を使う更新から重み減衰を分離する AdamW を提案した。学習率と重み減衰の設定や汎化性能への影響を実験で検討した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。全学習経路で使うAdamWのweight decayを確認する。次の二本で学習率曲線を読む。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「6. 学習の共通設定」から移行。学習対象が分かった後で、AdamWの更新則とweight
      decayの適用を読む。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「6. 学習の共通部品」から移行。optimizerの更新式を確認し、固定レシピのweight decayゼロを読む。'
---
