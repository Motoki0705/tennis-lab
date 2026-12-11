---
id: paper-2024-rho-1
type: paper
title: Not All Tokens Are What You Need for Pretraining
year: 2024
authors:
- Zhenghao Lin
- Zhibin Gou
- Yeyun Gong
- Xiao Liu
- Yelong Shen
- Ruochen Xu
- Chen Lin
- Yujiu Yang
- Jian Jiao
- Nan Duan
- Weizhu Chen
source: https://proceedings.neurips.cc/paper_files/paper/2024/hash/3322a9a72a1707de14badd5e552ff466-Abstract-Conference.html
external_ids:
  arxiv: '2404.07965'
  doi: 10.52202/079017-0914
schema_version: 1
author: ai
summaries:
- 現在モデルと参照モデルのtokenごとの損失差を使い、入力文脈を保ちながら損失の対象を選ぶSelective Language Modelingを検証した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#2750 §5.3.2 と #3138 の指定文献。文書の選別・教材化と、学習目的関数でのtoken選択の違いを確認する。'
---

テニスVLMコーパスへの適用条件と比較結果は[軸Cの文献レビュー](../../reports/tennis-vlm-cpt/axis-c-synthetic-data-review.md)を参照。
