---
id: paper-2023-doremi
type: paper
title: 'DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining'
year: 2023
authors:
- Sang Michael Xie
- Hieu Pham
- Xuanyi Dong
- Nan Du
- Hanxiao Liu
- Yifeng Lu
- Percy Liang
- Quoc V. Le
- Tengyu Ma
- Adams Wei Yu
source: https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html
external_ids:
  arxiv: '2305.10429'
  doi: 10.52202/075280-3059
schema_version: 1
author: ai
summaries:
- 参照モデルに対するドメイン別超過損失を小型proxyで評価し、Group DROで推定した混合比を本学習のサンプリングに使う。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#2750 §5.3.2 と #3138 の指定文献。競技・言語・形式の混合を測る単位と、自動で混合比を調整する場合の条件を調べる。'
---

テニスVLMコーパスへの適用条件と比較結果は[軸Cの文献レビュー](../../reports/tennis-vlm-cpt/axis-c-synthetic-data-review.md)を参照。
