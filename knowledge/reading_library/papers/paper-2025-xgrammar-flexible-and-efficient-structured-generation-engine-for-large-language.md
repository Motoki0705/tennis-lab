---
id: paper-2025-xgrammar-flexible-and-efficient-structured-generation-engine-for-large-language
type: paper
title: 'XGrammar: Flexible and Efficient Structured Generation Engine for Large Language
  Models'
schema_version: 1
year: 2025
authors:
- Yixin Dong
- Charlie F. Ruan
- Yaxing Cai
- Ziyi Xu
- Yilong Zhao
- Ruihang Lai
- Tianqi Chen
source: https://proceedings.mlsys.org/paper_files/paper/2025/hash/5c20ca4b0b20b0bd2f1d839dc605e70f-Abstract-Conference.html
external_ids:
  arxiv: '2411.15100'
author: ai
summaries:
- 文脈自由文法で制約した生成を効率化する XGrammar を提案した。文脈に依存しないトークンの事前判定と、残りのトークンを調べる際のスタック操作の高速化を組み合わせた。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「5. 制約付き生成と配信」から移行。vLLM側の名前指定呼び出しに使う文法制約の原典。ワークフローでは構文通過後にラベルを検証する。
      [arXiv](https://arxiv.org/abs/2411.15100)'
---
