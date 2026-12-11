---
id: paper-2017-mobilenets-efficient-convolutional-neural-networks-for-mobile-vision-applications
type: paper
title: 'MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications'
schema_version: 1
year: 2017
authors:
- Andrew G. Howard
- Menglong Zhu
- Bo Chen
- Dmitry Kalenichenko
- Weijun Wang
- Tobias Weyand
- Marco Andreetto
- Hartwig Adam
source: https://arxiv.org/abs/1704.04861
external_ids:
  arxiv: '1704.04861'
author: ai
summaries:
- 空間方向の depthwise 畳み込みとチャネル方向の pointwise 畳み込みを組み合わせた MobileNets を提案した。ネットワーク幅や入力解像度による精度と計算量の関係を調べた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「1. 画像特徴と出力」から移行。DPTのwiseブロックと密ヘッドに共通する空間・チャネル畳み込みの分解を読む。'
---
