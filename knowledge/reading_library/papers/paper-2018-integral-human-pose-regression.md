---
id: paper-2018-integral-human-pose-regression
type: paper
title: Integral Human Pose Regression
schema_version: 1
year: 2018
authors:
- Xiao Sun
- Bin Xiao
- Fangyin Wei
- Shuang Liang
- Yichen Wei
source: https://link.springer.com/chapter/10.1007/978-3-030-01231-1_33
external_ids:
  doi: 10.1007/978-3-030-01231-1_33
  arxiv: '1711.08229'
author: ai
summaries:
- 関節ヒートマップを正規化し、座標の期待値を取る微分可能な復号を提案した。ヒートマップによる表現を保ちながら座標の回帰損失で人の姿勢を学習できる。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「3. 教師と位置の復号」から移行。密なmapの座標期待値を読む。ここでは通常推論より、次のGAN比較で軌道を微分可能に取り出す経路に対応する。'
---
