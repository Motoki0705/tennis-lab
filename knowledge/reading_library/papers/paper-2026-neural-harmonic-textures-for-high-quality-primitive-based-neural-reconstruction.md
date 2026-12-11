---
id: paper-2026-neural-harmonic-textures-for-high-quality-primitive-based-neural-reconstruction
type: paper
title: Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction
schema_version: 1
year: 2026
authors:
- Jorge Condor
- Nicolas Moenne-Loccoz
- Merlin Nimier-David
- Piotr Didyk
- Zan Gojcic
- Qi Wu
source: https://arxiv.org/abs/2604.01204
external_ids:
  arxiv: '2604.01204'
author: ai
summaries:
- 各描画プリミティブの周りに潜在特徴を配置し、光線との交点で補間した特徴に周期活性化を適用する Neural Harmonic Textures を提案した。高周波の見えを表現する手法を新規視点合成で評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「2. 学習画像と教師」から移行。まず合成RGBの供給元となる新規視点描画を読む。α・深度を利用するCourt側のラベル生成へつながる。'
---
