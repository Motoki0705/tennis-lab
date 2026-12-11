---
id: paper-2017-least-squares-generative-adversarial-networks
type: paper
title: Least Squares Generative Adversarial Networks
schema_version: 1
year: 2017
authors:
- Xudong Mao
- Qing Li
- Haoran Xie
- Raymond Y.K. Lau
- Zhen Wang
- Stephen Paul Smolley
source: https://openaccess.thecvf.com/content_iccv_2017/html/Mao_Least_Squares_Generative_ICCV_2017_paper.html
external_ids:
  doi: 10.1109/iccv.2017.304
  arxiv: '1611.04076'
author: ai
summaries:
- 識別器の損失を最小二乗に置き換える LSGAN を提案した。勾配の消失を避ける考え方を示し、生成画像の品質と学習の安定性を比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「3. 教師と位置の復号」から移行。Integral Human Pose Regressionで得る座標列に、どのように識別器の勾配を与えるかを読む。'
---
