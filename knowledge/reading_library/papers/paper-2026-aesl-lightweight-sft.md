---
id: paper-2026-aesl-lightweight-sft
type: paper
title: Getting Your LLMs Ready for Reinforcement Learning with Lightweight SFT
schema_version: 1
year: 2026
authors:
- Xinran Li
- Guangda Huzhang
- Siqi Shen
- Qingguo Chen
- Zhao Xu
- Weihua Luo
- Kaifu Zhang
- Jun Lawrence Zhang
source: https://proceedings.iclr.cc/paper_files/paper/2026/hash/bebed4d2aaa8a0ebfcc9fd55ce811e83-Abstract-Conference.html
external_ids:
  openalex: W7139283094
author: ai
summaries:
- RL 前の SFT（コールドスタート）では、評価性能が最も高い SFT チェックポイントが、ベースモデルの分布から離れすぎる分布忘却のために RL 後の性能を最大化しないことが多いと示した。エントロピーや
  self-BLEU などの多様性指標による早期終了が性能による選択より信頼できると報告し、トークンと部分系列の単位で新しいパターンの習得とベースモデル分布の保持を釣り合わせる
  Adaptive Early-Stop Loss（AESL）を提案した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
- status: read
  author: user
---
