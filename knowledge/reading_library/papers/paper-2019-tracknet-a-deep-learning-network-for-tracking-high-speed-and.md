---
id: paper-2019-tracknet-a-deep-learning-network-for-tracking-high-speed-and
type: paper
title: 'TrackNet: A Deep Learning Network for Tracking High-speed and Tiny Objects
  in Sports Applications'
schema_version: 1
year: 2019
authors:
- Yu-Chuan Huang
- I-No Liao
- Ching-Hsuan Chen
- Tsì-Uí İk
- Wen-Chih Peng
source: https://ieeexplore.ieee.org/document/8909871/
external_ids:
  doi: 10.1109/avss.2019.8909871
  arxiv: '1907.03698'
author: ai
summaries:
- 放送テニス映像の小さく高速なボールをヒートマップで検出する TrackNet を提案した。連続するフレームから飛行のパターンを学び、ボールがぼけたり一時的に見えなくなったりする条件を扱う。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「1. 映像入力と特徴抽出」から移行。配布データの可視性とガウス型の点教師を確認し、後のMDDと復号を理解する土台にする。'
---
