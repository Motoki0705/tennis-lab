---
id: paper-2020-the-curious-case-of-neural-text-degeneration
type: paper
title: The Curious Case of Neural Text Degeneration
schema_version: 1
year: 2020
authors:
- Ari Holtzman
- Jan Buys
- Li Du
- Maxwell Forbes
- Yejin Choi
source: https://openreview.net/forum?id=rygGQyrFvH
external_ids:
  arxiv: '1904.09751'
author: ai
summaries:
- 累積確率が所定値を超える最小の上位トークン集合から次の語を選ぶ nucleus sampling を提案した。文章の反復、多様性、流暢さを他の復号方法と比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「5. 制約付き生成と配信」から移行。Fan 2018に続いて累積確率で制限する方法を読み、M2の思考条件で両方を併用する設定に戻る。'
---
