---
id: paper-2025-the-invisible-leash-why-rlvr-may-or-may-not-escape
type: paper
title: 'The Invisible Leash: Why RLVR May or May Not Escape Its Origin'
schema_version: 1
year: 2025
authors:
- Fang Wu
- Weihao Xuan
- Danny Xing
- Ximing Lu
- Mingjie Liu
- Yi Dong
- Zaid Harchaoui
- Yejin Choi
source: https://arxiv.org/abs/2507.14843
external_ids:
  arxiv: '2507.14843'
author: ai
summaries:
- 強化学習の前後で、各問題について検証可能な正解が標本中に残ったか、増えたか、失われたかを調べる評価法を提案した。調べた設定では pass@1 の改善と、到達できる問題の一部の喪失が併存した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「7. SFT・RLの評価指標」から移行。集計値の代わりに、GRPO前後で候補ごとに正解を出せるかの出入りを数える。Cover@τと同じ保存済み標本から計算できる。'
---
