---
id: paper-2026-conditional-memory-via-scalable-lookup-a-new-axis-of-sparsity
type: paper
title: 'Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language
  Models'
schema_version: 1
year: 2026
authors:
- Xin Cheng
- Wangding Zeng
- Damai Dai
- Qinyu Chen
- Bingxuan Wang
- Zhenda Xie
- Kezhao Huang
- Xingkai Yu
- Zhewen Hao
- Han Zhang
- Yu-Kun Li
- Huishuai Zhang
- Dongyan Zhao
- Wenfeng Liang
source: https://aclanthology.org/2026.acl-long.226/
external_ids:
  doi: 10.18653/v1/2026.acl-long.226
author: ai
summaries:
- 近傍の n-gram をキーに埋め込み表を引く条件付きメモリを提案した。ACL 版で Deep Sparse Embedding と呼ぶ静的な記憶と MoE の計算容量の配分、およびホストメモリからの先読みを検討した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「1. 映像入力と基盤VLM」から移行。Qiu 2026が引用する条件付きメモリの原典。ホストに表を置く運用を理解する。'
---
