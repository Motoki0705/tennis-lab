---
id: run-i3136-web-event-pilot
type: run
task: annotation
sequence: 3
recorded_at: '2026-12-02'
title: Webテニス接触イベントの棚卸しと8クリップpilot
issue: 3136
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  campaign: web-events-pilot-v1
  guide: tennis-v4-guide.v1
  visual_inputs: ball-mix-v2-jpeg-720p
  model: gpt-6.2-sol
  effort: max
  max_parallel_clips_by_run: [4, 4, 3]
  stage_timeout_seconds_by_run: [900, 900, 1500]
metrics:
  inventory_clips: 1034
  inventory_videos: 207
  inventory_channels: 21
  pilot_clips: 8
  adopted_events: 121
  excluded_contacts: 15
  unlabelable_intervals: 6
  preadjudication_disagreement_rate: 0.2540983606557377
  attempts: 34
  timeouts: 10
  worker_seconds: 24070.416330099106
  input_tokens_observed_lower_bound: 39753511
  output_tokens_observed_lower_bound: 591611
repro:
  commit: 33fc72accf6e3fa4a29059e1c0db003adc8b95d3
  branch: codex/parent-2750-issue-3136-primary
  command: .venv/bin/python knowledge/runs/run-i3136-web-event-pilot/verify_pilot.py --source-root "$SOURCE_ROOT" --ball-store "$BALL_STORE" --pilot-output "$PILOT_ROOT"
artifacts:
  run_dir: knowledge/runs/run-i3136-web-event-pilot
  output_dir: .worktree-outputs/parent-2750-issue-3136-primary/event_vlm/web-events-pilot-v1
parents: []
relations: []
papers: []
tags:
- annotation
- web-tennis
- v4-events
- pilot
---

## 棚卸し

公開試合・練習映像の207動画、21チャンネルに由来する1,034クリップを準備台帳で照合した。全705,950フレーム、3.7〜15.0秒、合計4時間17分54秒。元解像度は1920×1080が1,014クリップ、1280×720が20クリップ。元台帳の名目FPSは25が280件、60が194件、60000/1001と50が各175件で、残る210件も有理数のまま棚卸しに記録した。時刻には実PTSを使った。[FPS・チャンネル別集計](../../runs/run-i3136-web-event-pilot/inventory-summary.json)

| 既存split | 元YouTube動画 | クリップ |
| --- | ---: | ---: |
| train | 145 | 724 |
| val | 31 | 155 |
| test | 31 | 155 |

指定先には台帳が残り、元MP4は確認できなかった。映像には既存のball-mix-v2の720p JPEG全フレームを使った。準備台帳と全1,034件で元クリップ・元2D注釈のhash、フレームPTS、対象maskを照合した。出力は派生版 `web-events-pilot-v1`。検証時にも元2D注釈と準備台帳の全hashを照合した。

## pilotの品質

撮影条件とsplitを分け、8チャンネル各1本を選定した。一次注釈、同じ資料から作る盲検監査、不一致の裁定をそれぞれ独立したCodexセッションで実行した。全24セッション、8本の動画の5,387フレームについてhash、PTS、表示時間を照合した。採用121件の確度はcertain 99、probable 21、uncertain 1。ポイント外などの除外接触は15件、判定不能区間は6件。[動画・ラベルのパスとhash](../../runs/run-i3136-web-event-pilot/pilot-artifacts.json)

100 ms以内で対応した118組のうち、フレーム、分類、確度、不確かさのいずれかに差異がある組は27件。片側だけのイベントは一次・監査それぞれ2件で、全122候補の差異率は31/122（25.4%）。対応組のうち大分類・細分類・statusの差は12/118（10.2%）、フレーム差は12/118。8件すべてで裁定した。差異率は同じモデルと映像資料による再現性を測ったもので、精度評価用の独立した正解注釈は未作成。

| V4で少ないクラス | pilot採用数 | split |
| --- | ---: | --- |
| volley_center | 0 | — |
| net_in | 1 | test |
| service_let | 0 | — |
| smash | 0 | — |
| serve_underhand | 0 | — |
| volley_backhand | 3 | test |

- Tennis Hammersの335フレーム（11.178秒）で、手前の選手が体の反対側にラケットを伸ばすバック側ボレーを確認した。高い打点だけでスマッシュを判定せず、入射球、打球面、振り抜きを前後フレームで確認する。
- Winston Duの782フレーム（13.046秒）で、ネット付近の下降から急な上昇への変化と相手側への到達が根拠になった。単一視点の網と球の重なりには曖昧さが残り、`net_in` の確度はprobable。
- WTAの307フレーム（12.280秒）は一次のフォアボレーと監査のスマッシュが割れた。裁定では側方への短いブロックを根拠にフォアボレーを採用し、細分類の確信度を中にした。194フレームで手前選手に隠れたバウンドはprobableとして残した。

## 実測と外挿

34試行のうち24工程が完了し、10試行は時間切れ。バッチ画像提示に切り替え、残り工程を3並列・1工程1,500秒で回収した。最後の11試行はすべて成功。24工程の完了記録は入力23,453,471・出力484,655トークンで、時間切れの最後の観測値を足した下限は入力39,753,511（うちキャッシュ35,467,392）・出力591,611トークン。請求額は未取得。ジョブ経過は共有枠待ち込み合計3時間15分24秒、campaign内の経過は合計2時間40分56秒、各試行の経過の合計は6時間41分10秒。[実測と外挿の内訳](../../runs/run-i3136-web-event-pilot/metrics.json)

| 1,034クリップの試算 | 試行数 | 入力トークン | 出力トークン | ワーカー時間 | 3並列での理想経過 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 改訂promptの完了工程を各1回 | 3,102 | 約17.97億 | 約6,457万 | 約536時間 | 約7.5日 |
| 全pilot実績を単純に拡大 | 約4,395 | 約51.38億以上 | 約7,647万以上 | 約864時間 | 約12.0日 |

前者は画像をまとめたpromptの成功工程（一次5、監査7、裁定7）の役割別平均を合計した。両試算とも、共有枠待ち・日跨ぎ・クリップ間の負荷差がある。後者は初回promptの探索と時間切れを含むため、安定運用の速度を直接予測する値ではない。

全件へ進む場合、実測のある3並列を初期値とする。既存splitで見つかった少数クラスは4件ともtestにあり、trainへの増分は0件。pilotの判定や分布だけで事前学習・教師データ・checkpointの採用判断は更新しない。次の投下規模を決める際は、trainの少数クラス出現数、既存testの隔離、上記の費用見込みを照合する。

## 再照合

`SOURCE_ROOT` は既存chat_annotation、`BALL_STORE` はball-mix-v2、`PILOT_ROOT` は実装worktreeの `outputs/event_vlm/web-events-pilot-v1`。検証器は既存成果物を読み取り、ハッシュ、動画単位split、独立セッション、接触時刻、動画の表示時刻と表示時間を照合する。Gitに置くのは集計と小さな照合資料で、映像と全棚卸しJSONはローカル成果物に保存した。[照合スクリプト](../../runs/run-i3136-web-event-pilot/verify_pilot.py)
