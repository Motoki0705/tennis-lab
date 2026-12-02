---
id: run-i3136-web-event-partial
type: run
task: annotation
sequence: 4
recorded_at: '2026-12-02'
title: Webテニス接触イベントの停止時点の部分版
issue: 3136
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  campaign: web-events-v1
  guide: tennis-v4-guide.v1
  visual_inputs: ball-mix-v2-jpeg-720p
  model: gpt-6.2-sol
  effort: max
  parallel_clips: 30
  stage_timeout_seconds: 1500
  stopped_at_utc: '2026-12-02T04:13:01Z'
  annotation_commit: 4f634ca2fc5a259e1e1e8a473a9ffdd3c42450c5
metrics:
  target_clips: 1034
  confirmed_clips: 258
  confirmed_train_clips: 180
  confirmed_val_clips: 41
  confirmed_test_clips: 37
  interrupted_clips: 29
  failed_clips: 12
  unstarted_clips: 735
  adopted_events: 3514
  preadjudication_disagreements: 832
  preadjudication_candidates: 3550
  attempts: 837
  worker_seconds: 407214.1830341816
  input_tokens_observed_lower_bound: 409409628
  output_tokens_observed_lower_bound: 14292894
  pilot_overlap_clips: 4
repro:
  commit: c7cb31129864da1ba50a5c30d455354f929e40d2
  branch: codex/parent-2750-issue-3136-primary
  command: .venv/bin/python knowledge/runs/run-i3136-web-event-partial/verify_partial.py --dataset "$DATASET_ROOT" --campaign "$CAMPAIGN_ROOT"
artifacts:
  run_dir: knowledge/runs/run-i3136-web-event-partial
  output_dir: outputs/event_vlm/web-events-v1
  dataset_dir: data/event_vlm/web-events-v1
parents:
- run-i3136-web-event-pilot
relations: []
papers: []
tags:
- annotation
- web-tennis
- v4-events
---

## 停止と公開範囲

人間の判断で最初の30並列ジョブを2026-12-02 04:13:01 UTCに停止した。停止時に最終ラベルがあった258件を、既存の一次注釈、盲検監査、必要な裁定と突き合わせた。残る776件は途中中断29件（一次9、監査15、裁定5）、工程失敗12件（一次4、監査6、裁定2）、未着手735件。部分版のmanifestに、対象1,034件、停止時刻、除外したクリップID、工程と理由を記録した。採用済み258件のうち、結果台帳と動画の書き出しが中断された1件は、保存済みラベルと画像から結果台帳と動画を復元した。

| split | 対象 | 確定クリップ | 確定率 | 採用イベント |
| --- | ---: | ---: | ---: | ---: |
| train | 724 | 180 | 24.9% | 2,446 |
| val | 155 | 41 | 26.5% | 608 |
| test | 155 | 37 | 23.9% | 460 |
| 合計 | 1,034 | 258 | 25.0% | 3,514 |

着手した299件は計画順の先頭299件に一致した。確定したのは57動画、19チャンネル。Tennis Hammersは26/50（52%）、ATP Challengerは24/50（48%）、Double Sam - Only doubleは1/50（2%）。Intercollegiate Tennis Associationは0/45、Tennis with Shaneは0/50だった。splitの確定率は約24〜26%だが、動画とチャンネルに偏りがある。残りの動画に対するクラス頻度は推定していない。チャンネルごとの分母と確定数は集計とデータカードに保存した。[集計](../../runs/run-i3136-web-event-partial/metrics.json)

## ラベルと監査

| V4で少ないクラス | train | val | test | 合計 |
| --- | ---: | ---: | ---: | ---: |
| volley_center | 1 | 0 | 0 | 1 |
| net_in | 10 | 2 | 2 | 14 |
| service_let | 1 | 0 | 0 | 1 |
| smash | 31 | 9 | 5 | 45 |
| serve_underhand | 3 | 0 | 0 | 3 |
| volley_backhand | 51 | 12 | 13 | 76 |

確定258件の裁定前の比較では、100 ms以内の対応3,469組のうち751組に差があった。対応のない接触は一次のみ43件、監査のみ38件。差異は832/3,550候補（23.4%）、分類またはstatusの差は265/3,469組（7.6%）。241クリップで裁定し、17クリップは両レビューの判定が一致した。確定したラベルはcertain 2,857、probable 655、uncertain 2。ほかに除外された接触423件、判定不能区間375件を保持した。同じモデルの独立レビュー間の一致を測った。人手の正解との比較は未実施。

pilot 8件のうち4件（train 2、val 1、test 1）が部分版に含まれた。各版の採用56イベントすべてが100 ms以内で対応し、kind・subtype・statusが53/56、フレームまで同じものが51/56。フレーム不確かさや除外接触、判定不能区間を含むレビュー全体で一致したクリップは0件だった。部分版のラベルは30並列ジョブで確定したものを使った。

## 使用量

837試行のうち、ランナー完了801、停止28、時間切れ4、runtime error 3、CLI signal 1。804試行はランナーの使用量、32試行はトランスクリプトの最後の累積値を使った。1試行のトークンは観測できなかった。観測下限は入力409,409,628（うちキャッシュ325,788,288）、出力14,292,894トークン。停止28試行分の観測値も、入力10,648,903・出力237,450トークンとして含めた。全試行の経過時間合計は113時間6分54秒。ジョブ開始から停止時刻までは3時間55分52秒、サービス終了の実測は14,153.499秒。請求額は未取得。

## 固定版と照合

メインcheckoutの `data/event_vlm/web-events-v1` に固定した。既存の動画単位splitを継承し、学習は `sft/train`、検証と設定選定は `sft/val`、testは `evaluation/test` の評価専用。データカードは部分版の範囲とチャンネル別確定率を示す。注釈台帳と中断ファイルはメインcheckoutの `outputs/event_vlm/web-events-v1` に残した。

`DATASET_ROOT` と `CAMPAIGN_ROOT` にそれぞれメインcheckoutの固定版と注釈出力のパスを指定する。照合スクリプトは固定manifest、split別のラベル、元台帳、監査・裁定の参照、確認動画、試行台帳のハッシュを確認する。集計は部分版の範囲に限り、既存のproduction annotationやcheckpointの採用判断は更新しない。[照合スクリプト](../../runs/run-i3136-web-event-partial/verify_partial.py)
