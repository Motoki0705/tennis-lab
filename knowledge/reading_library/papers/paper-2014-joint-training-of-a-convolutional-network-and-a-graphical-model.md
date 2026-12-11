---
id: paper-2014-joint-training-of-a-convolutional-network-and-a-graphical-model
type: paper
title: Joint Training of a Convolutional Network and a Graphical Model for Human Pose
  Estimation
schema_version: 1
year: 2014
authors:
- Jonathan Tompson
- Arjun Jain
- Yann LeCun
- Christoph Bregler
source: https://proceedings.neurips.cc/paper_files/paper/2014/hash/893643e2dcd4b25212defd18141d58c4-Abstract.html
external_ids:
  arxiv: '1406.2984'
author: ai
summaries:
- 関節候補を推定する CNN と、関節同士の幾何関係を扱うマルコフ確率場を組み合わせた。両者を共同学習し、単眼画像からの人体姿勢推定で評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「2. 学習画像と教師」から移行。疎な座標をガウス型の密教師へ変える意味を押さえ、次にそのヒートマップの最適化を読む。'
---
