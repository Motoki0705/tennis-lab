---
id: paper-2014-dropout-a-simple-way-to-prevent-neural-networks-from-overfitting
type: paper
title: 'Dropout: A Simple Way to Prevent Neural Networks from Overfitting'
schema_version: 1
year: 2014
authors:
- Nitish Srivastava
- Geoffrey Hinton
- Alex Krizhevsky
- Ilya Sutskever
- Ruslan Salakhutdinov
source: https://jmlr.org/papers/v15/srivastava14a.html
external_ids:
  openalex: W2095705004
author: ai
summaries:
- 学習中にランダムにユニットを無効化し、特徴の共適応を抑える Dropout を提案した。推論時は重みをスケーリングし、多数の部分ネットワークの平均を近似する。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  ball_detection:
  - author: ai
    reason: '#3914 の ball_detection タブ「6. 最適化と学習拡張」から移行。明示選択のdropoutを確認する。次の再計算では学習時の乱数を再現する必要がある。'
---
