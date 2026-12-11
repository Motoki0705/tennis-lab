---
id: paper-2025-gated-attention-for-large-language-models-non-linearity-sparsity-and
type: paper
title: 'Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free'
schema_version: 1
year: 2025
authors:
- Zihan Qiu
- Zekun Wang
- Bo Zheng
- Zeyu Huang
- Kaiyue Wen
- Songlin Yang
- Rui Men
- Le Yu
- Fei Huang
- Suozhi Huang
- Dayiheng Liu
- Jingren Zhou
- Junyang Lin
source: https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html
external_ids:
  doi: 10.52202/085713-3345
  arxiv: '2505.06708'
author: ai
summaries:
- スケールドドット積注意の出力にヘッド別のシグモイドゲートを掛ける方式を評価した。ゲートの位置や構成を比較し、学習の安定性と注意の一部トークンへの集中の変化を報告した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「1. 映像入力と基盤VLM」から移行。密なQwenの全注意層に対応する出力ゲートを読み、Gated
      Delta Networksとの役割の違いを押さえる。'
---
