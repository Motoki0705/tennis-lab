---
id: paper-2026-pnlcalib-sports-field-registration-via-points-and-lines-optimization
type: paper
title: 'PnLCalib: Sports field registration via points and lines optimization'
schema_version: 1
year: 2026
authors:
- Marc Gutiérrez-Pérez
- Antonio Agudo
source: https://www.sciencedirect.com/science/article/pii/S1077314226000792
external_ids:
  doi: 10.1016/j.cviu.2026.104712
  arxiv: '2404.08401'
author: ai
summaries:
- サッカー場の3Dモデルと検出したキーポイントでカメラを校正し、検出ラインで非線形に精密化する PnLCalib を提案した。複数のサッカー放送データで校正を評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「3. 単画像のコート登録」から移行。点で初期化し、線で非線形に精密化する流れを比較する。PnLCalibは3Dカメラ校正、Courtのハイブリッドは平面Hを最適化する。
      [arXiv](https://arxiv.org/abs/2404.08401)'
---
