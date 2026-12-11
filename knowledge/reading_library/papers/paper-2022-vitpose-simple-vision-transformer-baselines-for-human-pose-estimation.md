---
id: paper-2022-vitpose-simple-vision-transformer-baselines-for-human-pose-estimation
type: paper
title: 'ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation'
schema_version: 1
year: 2022
authors:
- Yufei Xu
- Jing Zhang
- Qiming Zhang
- Dacheng Tao
source: https://proceedings.neurips.cc/paper_files/paper/2022/hash/fbb10d319d44f8c3b4720873e4177c65-Abstract-Conference.html
external_ids:
  doi: 10.52202/068431-2795
  arxiv: '2204.12484'
author: ai
summaries:
- 階層構成を持たない ViT と軽量なデコーダを使う2D姿勢推定器 ViTPose を提案した。バックボーンの規模や訓練方法を変え、人の関節推定性能を比較した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  tennis_scene:
  - author: ai
    reason: '#3914 の multiview_pose タブ「2. 2D関節推定」から移行。ViTとclassic decoderを接続した構成を読み、ViTPose-Hの既定設定と照合する。'
---
