---
id: paper-2024-matchtime
type: paper
title: 'MatchTime: Towards Automatic Soccer Game Commentary Generation'
year: 2024
authors:
- Jiayuan Rao
- Haoning Wu
- Chang Liu
- Yanfeng Wang
- Weidi Xie
source: https://aclanthology.org/2024.emnlp-main.99/
external_ids:
  doi: 10.18653/v1/2024.emnlp-main.99
  arxiv: '2406.18530'
schema_version: 1
author: ai
summaries:
- サッカー放送に付随する試合解説の時刻を人手で修正して評価基準を作り、自動再整列と選別を使った映像付き解説生成を比較した。
registrations:
- source: legacy_migration
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3138 の映像と言語の対応付けについて、TennisExpert が引く別競技の対照。言語側の時刻を実際の映像イベントと照合する根拠。'
---

実験条件・結果・再現範囲と本プロジェクトへの適用は[軸 D のレビュー](../../reports/tennis-vlm-cpt/axis-d-sports-video-review.md#matchtime)を参照。
