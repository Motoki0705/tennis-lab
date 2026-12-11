---
id: paper-2005-matching-with-prosac-progressive-sample-consensus
type: paper
title: Matching with PROSAC — Progressive Sample Consensus
schema_version: 1
year: 2005
authors:
- Ondřej Chum
- Jiří Matas
source: https://cmp.felk.cvut.cz/~chum/papers/chum-cvpr05b.pdf
external_ids:
  doi: 10.1109/cvpr.2005.221
author: ai
summaries:
- 対応点の信頼度順位を使い、順位上位の集合から標本を選んで候補範囲を段階的に広げる PROSAC を提案した。視点の離れた画像間の対応で RANSAC と比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「3. 単画像のコート登録」から移行。候補を信頼度の順で広げる点サンプラーを読む。CourtではKP信頼度を順位に使い、元と反転のテンプレートを試す。
      [著者PDF](https://cmp.felk.cvut.cz/~chum/papers/chum-cvpr05b.pdf#page=1)'
---
