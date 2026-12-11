---
id: paper-2025-does-reinforcement-learning-really-incentivize-reasoning-capacity-in-llms-beyond
type: paper
title: Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond
  the Base Model?
schema_version: 1
year: 2025
authors:
- Yang Yue (乐洋)
- Zhiqi Chen
- Rui Lu
- Andrew Zhao
- Zhaokai Wang
- Yang Yue (乐阳)
- Shiji Song
- Gao Huang
source: https://proceedings.neurips.cc/paper_files/paper/2025/hash/537d5aa768c2d534016a4d06f87bc8fb-Abstract-Conference.html
external_ids:
  doi: 10.52202/085713-1933
  arxiv: '2504.13837'
author: ai
summaries:
- 検証可能な報酬による強化学習前後の推論を、異なる試行数における pass@k で比較した。対象モデルでは少ない試行で正解が増える一方、多数回で到達できる問題の範囲が狭まる場合を報告した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「4. 複視点QAと評価」から移行。RL済みモデルのpass@kが、少数試行と多数試行でどう変わるかを読む。Run
      Aの候補ごと1出力の精度に、どこまでの解釈を与えられるかが分かる。'
---
