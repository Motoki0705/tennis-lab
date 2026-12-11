---
id: paper-2019-a-study-of-bfloat16-for-deep-learning-training
type: paper
title: A Study of BFLOAT16 for Deep Learning Training
schema_version: 1
year: 2019
authors:
- Dhiraj Kalamkar
- Dheevatsa Mudigere
- Naveen Mellempudi
- Dipankar Das
- Kunal Banerjee
- Sasikanth Avancha
- Dharma Teja Vooturi
- Nataraj Jammalamadaka
- Jianyu Huang
- Hector Yuen
- Jiyan Yang
- Jongsoo Park
- Alexander Heinecke
- Evangelos Georganas
- Sudarshan Srinivasan
- Abhisek Kundu
- Misha Smelyanskiy
- Bharat Kaul
- Pradeep Dubey
source: https://arxiv.org/abs/1905.12322
external_ids:
  arxiv: '1905.12322'
author: ai
summaries:
- FP32 と同じ指数範囲を持つ BFLOAT16 を使った深層学習の訓練を実験的に調べた。画像、音声、言語などのモデルで FP32 訓練と精度を比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。BF16の数値特性を読む。差分、損失、サンプリングに残したFP32境界を確認する。'
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「6. 学習の共通設定」から移行。更新を再現する際の数値形式を確認し、姿勢計算が保持する精度との境界を読む。'
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「6. 学習の共通部品」から移行。標準のBF16演算とFP32損失の設計を読む。'
---
