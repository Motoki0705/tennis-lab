---
id: paper-2026-datacomp-vlm
type: paper
title: 'DataComp-VLM: Improved Open Datasets for Vision-Language Models'
year: 2026
authors:
- Matteo Farina
- Vishaal Udandarao
- Thao Nguyen
- Selim Kuzucu
- Maximilian Böther
- Andreas Hochlehnert
- Adhiraj Ghosh
- Marianna Nezhurina
- Karsten Roth
- Joschka Struber
- Yuhui Zhang
- Sebastian Dziadzio
- Elaine Sui
- Soumya Jahagirdar
- Dhruba Ghosh
- Hasan Hammoud
- Thomas De Min
- Simone Caldarella
- Jehanzeb Mirza
- Sedrick Keh
- Mehdi Cherti
- Hilde Kuehne
- Bernt Schiele
- Serena Yeung-Levy
- Muhammad Ferjad Naeem
- Federico Tombari
- Ana Klimovic
- Elisa Ricci
- Matthias Bethge
- Sewoong Oh
- Ameya Prabhu
- Alessio Tonioni
- Jenia Jitsev
- Massimiliano Mancini
- Ludwig Schmidt
- Nikhil Parthasarathy
source: https://arxiv.org/abs/2606.28551v3
external_ids:
  arxiv: '2606.28551'
schema_version: 1
author: ai
summaries:
- 固定したVLMの初回マルチモーダル学習でデータ選別と4種のデータ混合を比較し、上流での選別済み度や学習予算が結果を左右することを示した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: 'Issue #3138で、DataComp-LMの固定予算比較を画像・言語へ広げた条件を確認し、既存Video VLMへのテキストCPTと区別してコーパスの対照条件を設計するために参照する。'
---

[軸Bの読解メモと適用限界](../../reports/tennis-vlm-cpt/axis-b-web-corpus-review.md#datacomp-vlm)
