---
id: run-i3142-meiji-v4-teacher-pilot-s3142
type: run
task: event_vlm
sequence: 4
recorded_at: '2026-12-02'
title: 明治V4の映像根拠付きイベント教師の生成・監査pilot
issue: 3142
provider: codex
date: '2026-12-02'
status: done
summary_impact: none
config:
  input: data/event_vlm/meiji-v4-short-windows-v2
  input_manifest_sha256: f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea
  split: train
  seed: 3142
  shared_window_seconds: [1, 1]
  shared_camera_ids: [cam0, cam3]
  shared_size: [640, 360]
  adjudication_window_seconds: [2, 3]
  adjudication_views: all_saved_cameras
  adjudication_size: [480, 270]
  sample_fps: 8
  codex_cli: 0.172.0
  model: gpt-6.2-sol
  effort: max
  service_tier: default
  parallel_sessions: 10
metrics:
  train_population: 903
  pilot_candidates: 40
  blind_comparable: 35
  blind_agreements: 22
  blind_unresolved: 11
  adjudications: 18
  conditioned_generations: 8
  initial_audits: 30
  initial_audit_passes: 22
  reaudits: 8
  reaudit_passes: 7
  accepted_teachers: 22
  accepted_conditioned_teachers: 1
  accepted_no_event_teachers: 1
  label_issues: 1
  attempts: 113
  successful_requests: 112
  attempts_with_missing_token_counters: 1
  observed_input_tokens: 50074151
  observed_cached_input_tokens: 44015616
  observed_uncached_input_tokens: 6058535
  observed_output_tokens: 1485639
  attempt_elapsed_seconds: 44145.75
  active_wall_seconds: 6722.65
repro:
  commit: 6ac7fb07a430d5a66df60ae7bdd31096e78693a9
  command: >-
    .venv/bin/python -m src.tasks.event_vlm.teacher verify
    --dataset data/event_vlm/meiji-v4-short-windows-v2
    --manifest-sha256 f9c21df846b75b19de68eae8af2684dddd37dfc100e19889618f87ecdd133bea
    --scope pilot
artifacts:
  output_dir: data/event_vlm/meiji-v4-teachers-v1/pilot
  release_manifest_sha256: 499db5885181260a488b9082e2656a9c109e5fc0c99be9db85e43e03107f2c3f
  completed_attempts_sha256: 6daf1dbe05775e9f736870fdec52f4ec0120c022e5139e9b66c4bb4a6d7b2cea
  report_sha256: c0893e3438a513bcd5103389c0faa1259e4dfd04de4d2e4c7c99801e4a156800
parents:
- run-i2733-meiji-event-labels-v4
---

## 結果

V4 train 903候補（oracle 414件、上流489件）から、候補種別・期待クラス・契約上の保留理由で層化して40候補を抽出した。oracle 23件、上流17件で、負例契約に合う上流FPを3件含む。各生成、裁定、監査、修復、再監査を新規Codexセッションで行った。通常の監査対象はクラスと候補種別ごとに残りの25%以上・最低5件で、少数クラス、サーブ・ネット、ラベル条件付き、負例は全件を対象とした。pilotで適格な下書き30件はすべて抽出された。[実装PR #3244](https://github.com/Motoki0705/tennis-lab/pull/3244) · [短窓の入力と候補照合](../../reports/meiji-v4-event-vlm-inputs.md)

- **盲検**は比較できる35件のうち22件が一致（62.9%）。oracleは15/22、上流は7/13。全40件の `unresolved` は11件。そのうち10件は比較可能な候補だった。
- **独立裁定**は18件で、再生成を認めた8件、除外9件、ラベル疑義1件。除外9件のうち5件は契約上の保留（未確定GT、時刻ずれ、注釈範囲外、同種別の除外注釈、別種別の除外注釈の近傍が各1件）。残る4件は再サーブの根拠が窓外の `service_let` 3候補と、着地が映らないバウンド1件。
- **ラベル条件付き再生成**は8件。打球種別6件と上流FPの2件で、裁定の支持を受けて同じ共有シートから出力した。初回監査で合格したのは、cam3で打球前の弾みと振りを確認した `clip_061/e003` のバックハンド1件。採用教師の1/22（4.5%）に相当する。
- **初回監査**は22/30合格（73.3%）。盲検一致の下書きは21/22、ラベル条件付きは1/8。8件の不合格すべてに映像にない主張、確実性、最終判定の指摘があり、5件は具体的な観測、1件は時系列にも指摘があった。合法性での不合格は0件。
- **修復と再監査**では、スイングの細分類を裏付けられない5件、ポイント開始を確認できない下手サーブ1件、球の下降と反転から着地を否定できないFP 2件を修復し、8件すべてが `unresolved` になった。うち7件はその判断として再監査に合格（87.5%）し、1件はcam0 f248の背景に対する球位置の記述で再度不合格だった。8件とも根拠付き教師の採用対象から外れた。

| V4注釈の確定度・候補の状態 | 選定 | 盲検一致 / 比較可能 | 初回監査合格 / 監査 | 学習用採用 |
| --- | ---: | ---: | ---: | ---: |
| `certain`（時刻ずれ1件を含む） | 32 | 21/31 | 21/27 | 21 |
| `probable` | 1 | 0/1 | 0/0 | 0 |
| `uncertain` | 1 | 0/0 | 0/0 | 0 |
| GTなし・負例契約を満たす上流FP | 3 | 1/3 | 1/3 | 1 |
| GTなし・範囲外または除外注釈近傍 | 3 | 0/0 | 0/0 | 0 |

最終採用22件、除外17件、疑義1件。採用した内訳はoracle 16件、上流TP 5件、上流FP 1件。21陽性はGTの大分類・詳細分類と一致し、負例はcoverage内のFPで近傍に採用・除外注釈がない。照合結果と矛盾する採用は0件で、既存の `for_training=True` 検証を全件通過した。採用クラス数は上手サーブ3、下手サーブ2、フォアグラウンドストローク3、バックグラウンドストローク2、スマッシュ3、フォアボレー1、バックボレー1、バウンド2、ネットフォルト3、ネットイン1、負例1。センターボレーとサービスレットは採用0件だった。

### ラベル疑義

`video_000/clip_035/oracle_gt/e041`（f2045）は既存V4の `certain`、`shot/volley_forehand`。既存Pass 2では、前衛接触後の同側後衛の接触をポイント終了原因の連続接触と判断した。今回の独立裁定は、cam0で相手側の両選手がf2038から手を伸ばし、cam0・cam1のf2052前後で手を合わせる動きと、cam3のf2045前後で後衛へ戻る球を根拠に、ポイント終了後の球回収と判断した。両者の違いは接触の有無よりもポイント終了時刻にある。V4を読み取り専用で参照し、本件を派生層の `label-issues.jsonl` に残した。[V4の採用根拠](../../runs/run-i2733-meiji-event-labels-v4/README.md)

### 映像付きの確認例

実装worktreeの `outputs/event_vlm/meiji-v4-teachers-v1/pilot/examples/index.html` に6例と共有シート18枚がある。シートのリンク先とPNGデコードを確認した。

| 例 | 結果と確認点 |
| --- | --- |
| `clip_014/oracle_gt/e004` | `smash` 採用。f254の頭上スイングと前後の球の反転 |
| `clip_049/upstream_pred/330-bounce` | `no_event` 採用。cam3でf330の球は弧の頂点付近にあり、コート面・ネット・選手から離れている |
| `clip_000/oracle_gt/e004` | センターボレーの初回監査は不合格。視点によってラケットの正面投影が変わり、修復後は `unresolved` |
| `clip_035/oracle_gt/e041` | ポイント終了境界のラベル疑義 |
| `clip_009/oracle_gt/e011` | `serve_overhead` 採用。トスの上昇・下降とf606の振り |
| `clip_011/oracle_gt/e002` | `net_fault` 採用。f166前後の球の下降とネットの動き |

## 使用量・時間

実行はローカルjob `20261202T043655Z_21df7cf1dbbc_i3142-teacher-pilot` と再開job `20261202T045812Z_92e5915b9dbe_i3142-teacher-pilot-resume` に記録した。初回HEAD `f1c17745ab0683586be3dcfc4a55603334da2009` で使用量の解析エラーが発生し、完了応答10件を再開HEADでログと照合して回収した。盲検1試行が旧600秒上限でタイムアウトしたため使用量は112/113試行で観測した。CLIの429記録は0件。表の入力はキャッシュ込みで、課金額は未取得。

| 工程 | 試行 | 入力 tokens | キャッシュ入力 | 非キャッシュ入力 | 出力 tokens | 試行の累積秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 盲検 | 41 | 21,233,877 | 18,954,624 | 2,279,253 | 645,450 | 18,030.34 |
| 裁定 | 18 | 9,632,189 | 8,537,344 | 1,094,845 | 209,043 | 6,229.35 |
| ラベル条件付き | 8 | 2,926,224 | 2,440,960 | 485,264 | 100,051 | 3,069.76 |
| 初回監査 | 30 | 11,764,637 | 10,245,120 | 1,519,517 | 381,534 | 12,114.73 |
| 修復 | 8 | 1,632,060 | 1,371,264 | 260,796 | 67,124 | 2,399.17 |
| 再監査 | 8 | 2,885,164 | 2,466,304 | 418,860 | 82,437 | 2,302.41 |
| 計 | 113 | 50,074,151 | 44,015,616 | 6,058,535 | 1,485,639 | 44,145.75 |
| 選定1候補あたり | 2.83 | 1,251,854 | 1,100,390 | 151,463 | 37,141 | 1,103.64 |

初回と再開の起動後経過は合計6,722.65秒（1時間52分）、40候補で168.07秒/候補。試行の累積時間は並列実行分を含む。

### train 903候補への外挿

pilotの候補層別の裁定率・再生成率、全件時の監査枠、初回監査の不合格率8/30を適用した。予想リクエストは盲検903、裁定248、ラベル条件付き55、初回監査348、修復と再監査各約93。試行数には盲検で観測した再試行率を含めた。

| 指標 | 903候補での試算 | 1候補あたり |
| --- | ---: | ---: |
| 試行 | 1,762 | 1.95 |
| 入力 tokens（キャッシュ込み） | 821,052,310 | 909,250 |
| キャッシュ入力 tokens | 725,667,046 | 803,618 |
| 非キャッシュ入力 tokens | 95,385,264 | 105,632 |
| 出力 tokens | 24,299,734 | 26,910 |
| 試行の累積秒 | 709,035 | 785.20 |
| 10並列の理想経過 | 19.70時間 | 78.52秒 |
| pilotの稼働率で補正した経過 | 29.99時間 | 119.56秒 |

各層のpilotは1〜3候補で、同じ注釈を参照するoracleと上流候補もある。市況や課金額に換算せず、観測できた使用量だけを外挿した。タイムアウト試行の未計測トークン、他campaignとの同時稼働、入力やpromptの変更で試算は動く。19.70時間と29.99時間は稼働率の異なる2条件の試算。

## pilotで確定した範囲

サービスレットの再サーブはV4 trainの2イベントで500・909フレーム後にあり、候補前2秒・後3秒の裁定入力でも確認できなかった。サーブ再試行を教師の根拠として使うには、共有入力または判定契約を見直す必要がある。FP 2件ではプレーヤーの歩行だけで `no_event` を推定し、監査が球の折り返しを指摘した。球の前後の軌道、打球の左右、ポイント境界を判別できるかどうかが、採用の制約になった。[窓長の根拠](../../../src/tasks/event_vlm/README.md#最大窓の前後長)

2026-12-02に人間は教師生成を40候補のpilotで終了し、採用22件を版付き教師として確定した。全件費用の外挿はこの判断時の資料として残す。研究サマリーは標準構成についての既存判断を引き継ぐ。[判断の記録](https://github.com/Motoki0705/tennis-lab/issues/3142#issuecomment-7340053817)

## 正式レビュー後の公開層

元の生成・監査をまとめた commit は `b0ce79195cebac2e677ca2d1fdeae065138a9e51`。レビュー後は保存済みの完了イベントと応答を使い、固定窓から描き直したシートと照合してローカルで再構築した。再構築の commit は `d8c893a5e85c1636642affa1a3e69d56879642e5`、公開先での照合は上記の `repro.commit`。

公開層は `event_vlm.teacher_release.v2`。採用22行の生成・監査の試行IDと応答SHA-256、保存済み応答112件を参照できる。検証では40候補・22教師・113試行が一致した。教師本文・試行台帳・集計は旧層とバイト一致し、採否と使用量の実測はここに記載した値を引き継ぐ。旧manifestのSHA-256は `9e2fb68c4c152b203bc77a63d7a57e402eadfcafeb2ffc29d1e647d85bb78e40`。manifestの版と来歴を追加したファイル目録の変更により、再構築後のハッシュは上記の値になった。[正式レビューを反映した実装PR](https://github.com/Motoki0705/tennis-lab/pull/3244)
