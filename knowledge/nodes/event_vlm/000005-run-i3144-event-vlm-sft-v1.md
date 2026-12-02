---
id: run-i3144-event-vlm-sft-v1
type: run
task: event_vlm
sequence: 5
recorded_at: '2026-12-02'
title: 明治V4とWeb部分版の詳細イベントSFT入力を固定
issue: 3144
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  version: event-vlm-sft-v1
  stored_window_seconds: [2, 3]
  probe_context_seconds: [1, 1]
  probe_fps: 8
  probe_size: [640, 360]
  meiji_probe_views: [cam0, cam3]
  web_probe_views: [cam0]
  web_source_jpeg_size: [1280, 720]
  planning_support: {train: 30, val: 20, test: 20}
metrics:
  meiji_independent_contacts: 620
  web_independent_contacts: 3514
  web_confirmed_clips: 258
  web_vfr_clips: 18
  web_windows_seconds: 4718.797
  train_a1_candidates: 3349
  train_a2_candidates: 22
  label_conditioned_teachers: 1
  val_candidates: 848
  test_candidates: 664
  split_collisions: 0
  local_files_verified: 3521
  meiji_window_files_verified: 4392
  vfr_replay_matched_windows: 15
  processor_measurements: 100
  shortage_train: 90
  shortage_val: 87
  shortage_test: 89
repro:
  commit: 74c1377ff9642c822adcd9c9594199d049abc3ec
  command: >-
    .venv/bin/python -m src.tasks.event_vlm.sft.release
    --web-campaign "$EVENT_VLM_WEB_CAMPAIGN" verify
    --dataset data/event_vlm/event-vlm-sft-v1
    --sha256 6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285
artifacts:
  run_dir: knowledge/runs/run-i3144-event-vlm-sft-v1
  dataset_dir: data/event_vlm/event-vlm-sft-v1
  web_windows_manifest_sha256: 863c726493185e4ce4145a50bc4599830f06390e4d943b25451b35ff9d2d1323
  dataset_manifest_sha256: 6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285
  sha256sums_sha256: 2850abc11e235ddbd160ae0054e9409b009c4828014800aa970b928e4aac64f8
parents:
- run-event-vlm-input-grid
- run-i3142-meiji-v4-teacher-pilot-s3142
- run-i3136-web-event-partial
relations: []
papers: []
tags: []
---

## 固定入力と窓

明治multiview-v4の短窓、Web注釈の停止時点の部分版、明治V4の公開済み推論教師pilotの3 manifestをSHA-256で照合した。V4の短窓は既存の4視点を参照した。Webは注釈の確認に使った720p JPEGと準備台帳を照合し、候補の前2秒・後3秒を表示順PTSで切り出した。各窓の開始にIDRを置き、クリップごとに1回の符号化から窓を取り出した。候補3,514件のクラス内訳は固定Web部分版の集計とsplit別に一致した。採用候補0件のWebクリップ18本も、元動画・splitの来歴を保持した。[組立て手順](../../../src/tasks/event_vlm/sft/README.md)

## 候補と教師

A1は全train候補3,349件を対象とする。ポイント外などの除外接触、時刻ずれ、未確認の上流FPは保留として残し、独立監査で採用された1候補の非接触を分類ラベルに含める。A2はV4 pilotの採用22件（ラベル条件付き1件、4.5%）で、同じ候補のA1を比較用入力として作れる。根拠文・観測には監査時と同じ前後1秒・8 fps・cam0/cam3・640×360の入力を対応させる。val 848件とtest 664件は評価入力と参照ラベルを保持する。[データカード](../../runs/run-i3144-event-vlm-sft-v1/DATA_CARD.md)

## 少数クラス

V4のoracle注釈620件と硬式Webの採用注釈3,514件を1接触につき一度数えた。追加量の目安をクラスあたりtrain 30、val/test各20と置くと、6少数クラスに必要な接触はtrain 90、val 87、test 89件となる。競技別内訳とWebでの観測率に基づく追加クリップの試算はデータカードにある。追加接触数は目安への算術的な差分で、クリップ数の試算は停止時のチャンネルと競技の混合に依存する。Webで未観測のクラスは追加クリップ数の外挿に必要な観測がない。[少数クラスの表](../../runs/run-i3144-event-vlm-sft-v1/DATA_CARD.md#少数クラスと追加収集の目安)

## 隔離と再現

trainの採り込みを固定候補のsplitと照合し、採用教師22件がtrainの候補と共有入力に一致した。val/testの教師は0件。明治では同一試合の各カメラの物理フレーム範囲276件のsplit間の交差を検査した。Webの57元動画はtrain 39、val 10、test 8に分かれる。両ソースの元録画ハッシュとクリップ・窓を照合し、保存来歴または実体ハッシュの衝突は0件だった。加工された転載の同定には映像内容の別検査が必要となる。版内3,521ファイルと参照先の明治短窓4,392ファイルの実バイトをSHA-256で照合した。[検査結果](../../runs/run-i3144-event-vlm-sft-v1/verification.json)

可変PTSのtrain 1クリップを再生成し、候補行15、窓行15、MP4実体15本がフル版と一致した。先行する等間隔PTSの試験1クリップでも10候補・10窓・10本が一致した。Web全件の処理は `20261202T102006Z_d4daa605ce59_i3144-web-windows`（4,718.797秒、終了値0）。組立て・照合・計測は `20261202T114026Z_975aa76bcbce_i3144-assemble-verify-measure`（資源取得後900.142秒、終了値0）。可変PTSの再生成は `20261202T114124Z_60b1a3597deb_i3144-reproduce-vfr-accepted-clip`（資源取得後101.222秒、終了値0）。[可変PTSの照合ログ](../../runs/run-i3144-event-vlm-sft-v1/web-replay.json)

準備台帳・キャンペーン出力・固定JPEGの置き場所は組立て手順に従って設定する。現行CLIの `verify` は組立て手順に、実測時に使ったコマンドは冒頭の `repro` にある。フル版の再生成に続けて照合する場合は、以下の `--clip-id` と新規出力先を指定する。

~~~bash
.venv/bin/python -m src.tasks.event_vlm.sft web-windows \
  --dataset data/event_vlm/web-events-v1 \
  --campaign "$EVENT_VLM_WEB_CAMPAIGN" --prepared "$EVENT_VLM_WEB_PREPARED" \
  --evidence-cache "$EVENT_VLM_WEB_EVIDENCE" --output "$EVENT_VLM_WEB_REPLAY" \
  --clip-id 0rEajKxTiwI__0e222f9caa2fb492__f000009523-000010302
.venv/bin/python knowledge/runs/run-i3144-event-vlm-sft-v1/compare_web_clip.py \
  --reference "$EVENT_VLM_WEB_WINDOWS" \
  --reference-sha256 863c726493185e4ce4145a50bc4599830f06390e4d943b25451b35ff9d2d1323 \
  --replay "$EVENT_VLM_WEB_REPLAY"
~~~

## token計測とテスト

各モデルでA1の代表3条件とA2の全22候補を計測し、計100条件のtokenと監督対象を確認した。A2は最大4,543 tokenで、4,096の上限をM1で15件、M2/M3/M4で各21件が超過した。8,192超過は全条件で0件。4モデルで確認したpackingは3例のtoken、loss mask、視覚batchの順序と境界を保持した。[実token表](../../runs/run-i3144-event-vlm-sft-v1/token-summary.md)

既存のEvent VLMと共通注釈処理の回帰テストは822件成功（873.86秒、`local_data` 12件は別実行）。固定資産を用いたprocessorテスト12件も成功（58.77秒）。実processor検証は各revisionをmodule fixtureで1回ロードし、同じ映像でA1/A2、入力部分のmask、上限1 token超過とpackingを個別に確かめた。追加テストの最長はM1の5.76秒で、実際の視覚token展開を含む。現行CLIではリポジトリからの相対パスと不正な入力先の拒否を検証し、既存CLIと合わせて6件成功した（6.77秒）。

研究サマリーの標準構成に対し、データ版と入力契約の検証を新たな実験資料として記録する。
