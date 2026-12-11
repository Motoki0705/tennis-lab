---
id: paper-2019-sports-camera-calibration-via-synthetic-data
type: paper
title: Sports Camera Calibration via Synthetic Data
schema_version: 1
year: 2019
authors:
- Jianhui Chen
- James J. Little
source: https://openaccess.thecvf.com/content_CVPRW_2019/html/CVSports/Chen_Sports_Camera_Calibration_via_Synthetic_Data_CVPRW_2019_paper.html
external_ids:
  doi: 10.1109/cvprw.2019.00305
author: ai
summaries:
- カメラ姿勢とフィールド線画像を合成してデータベースを作り、実画像の線から近い姿勢を検索した。線の距離画像で姿勢を精密化し、放送画像からの単眼校正を評価した。
registrations:
- source: user_request
reading:
- status: unverified
  author: ai
adoptions:
  court_detection:
  - author: ai
    reason: '#3914 の court_detection タブ「2. 学習画像と教師」から移行。合成カメラ分布が実画像での校正にどう影響するかを比較する。原典の合成エッジと姿勢検索を、Courtの再構成シーンRGBと教師生成に照らして読む。
      [CVF版](https://openaccess.thecvf.com/content_CVPRW_2019/papers/CVSports/Chen_Sports_Camera_Calibration_via_Synthetic_Data_CVPRW_2019_paper.pdf#page=1)'
---
