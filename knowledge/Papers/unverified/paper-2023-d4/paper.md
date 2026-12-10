---
id: paper-2023-d4
type: paper
title: 'D4: Improving LLM Pretraining via Document De-Duplication and Diversification'
year: 2023
authors:
- Kushal Tirumala
- Daniel Simig
- Armen Aghajanyan
- Ari S. Morcos
tasks:
- tennis_scene
source: https://arxiv.org/abs/2308.12284v1
summary: MinHash済みWeb文書を埋め込みで重複除去し、再クラスタリング後に密集部分を削減するデータ選別を、固定tokenと反復学習で比較した。
reason: 'Issue #3138の起点文献。近似一致後の意味的重複と、選別した文書の反復時の効果を判断するために参照する。'
external_ids:
  arxiv: '2308.12284'
---

[軸Bの読解メモと適用限界](../../reports/tennis-vlm-cpt/axis-b-web-corpus-review.md#d4)
