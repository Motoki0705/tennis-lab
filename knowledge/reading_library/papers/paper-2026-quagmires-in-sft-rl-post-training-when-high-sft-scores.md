---
id: paper-2026-quagmires-in-sft-rl-post-training-when-high-sft-scores
type: paper
title: 'Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to
  Use Instead'
schema_version: 1
year: 2026
authors:
- Feiyang Kang
- Michael Kuchnik
- Karthik Padthe
- Marin Vlastelica
- Ruoxi Jia
- Carole-Jean Wu
- Newsha Ardalani
source: https://proceedings.iclr.cc/paper_files/paper/2026/hash/5d6ae8ba43ecb378030753c4408ef9bd-Abstract-Conference.html
external_ids:
  arxiv: '2510.01624'
author: ai
summaries:
- SFT 直後の推論精度と、その後に検証可能な報酬で強化学習した精度の関係を比較した。保留推論問題での損失と大きい k の pass@k が、強化学習後の性能を予測する指標になり得ると報告した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  event_vlm:
  - author: ai
    reason: '#3914 の event_vlm タブ「7. SFT・RLの評価指標」から移行。GRPOの前にどのSFT checkpointを選ぶかを扱う。現行はpass@16でRun
      Aの初期値を選んでおり、その判断を支える研究。 [arXiv](https://arxiv.org/abs/2510.01624)'
---
