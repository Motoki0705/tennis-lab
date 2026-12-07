# reviewed_sequence の予測欠測

先行の境界 `a157dc981aa8e88fac8d1282774fdbd4c8f48e89` で `no_candidate` だった727件を、保存済みの別の根拠、新しい推定、現在の観測範囲では原理的に予測不能のいずれかに分類した。件数はテスト11クリップを含む。下の突合で値を読んだのは train と val のみ。ここで挙げる候補は監査 CLI の予測には追加していない。

| 理由 | 件数 | 分類 | DB の根拠と不足 |
| --- | ---: | --- | --- |
| `no_confirmed_scoring_anchor` | 256 | 保存済みの別根拠 | `team_pair_assignments.pair_key` を、試合開始の割当条件と、対応地点の `match_sequence_points.facts.server_pair` / `server_team` または同じ遷移の `match_sequence_transitions.facts` に結ぶ。既知の2組と、A/B 対応が矛盾しない場合の候補。S3 が系列取り込み時に通常のアンカーを作らない経路を通っている。 |
| `court_pair_unresolved` | 165 | 新しい推定 | 先行の `team_pair_assignments` 行は `pair_key` と `court_side` が空。別区間に保存済みのペアがあっても当該区間との対応が必要。ペアを推定した後に A/B へ結べる。 |
| `court_roster_incomplete` | 130 | 新しい推定 | `team_pair_assignments.evidence_json.pair_missing_reason` は同時に使える根の不足を示す。前後の確定ペアや `player_identity_maps` の区間、`player_position_samples` の観測時点を使う場合も、遮蔽中の同一ペアとコート側の連続性を判定する必要がある。 |
| `court_roster_not_stable` | 35 | 新しい推定 | `team_pair_assignments.evidence_json.min_stable_seconds` に達しない区間。前後の `pair_key` と短区間の追跡 ID があっても、0.25 秒未満の区間に引き継げるかは既存の保存値から一意に決まらない。 |
| `point_or_value_unobserved` の終了原因 | 34 | 保存済みの別根拠がある場合と新しい推定が必要な場合 | 同一クリップの `point_outcome_gt_labels.terminal_cause` に独立レビュー済みの値がある場合は引ける。同じ GT との採点では同一出典になる。GT を使わない予測では `match_sequence_options.evidence.local_outcome` と決着打の `shot_geometry_features` を再判定する必要がある。 |
| `point_or_value_unobserved` のサーバー／勝者ペア・打者 | 5 | 新しい推定 | `match_sequence_points.facts` の候補が空。打者行の `shot_hitter_estimates.local_player_id` が解決し、同時点に `player_identity_maps.global_player_id` があれば受け渡せる事例がある。先行試行や開始が見えない `clip_039` は、開幕の観測なしでは番号とペアを一意に結べない。 |
| `point_or_value_unobserved` のサーブ番号 | 2 | 新しい推定 | `match_sequence_points.attempts.*.facts.number` の候補なし。先行サーブの成立、フォルト、レットを区別してから番号を出す必要がある。 |
| `tracking_gap` | 32 | 新しい推定 | `shot_geometry_features.landing_missing_reason` に着弾観測の欠測。軌道の新規推定、別視点、または独立レビューが必要。 |
| `ambiguous_event_order` | 16 | 新しい推定 | `ball_events.frame` と `frame_uncertainty` の順序が重なる。前後の打球と着弾を再対応する必要がある。 |
| `gt_serve_number_unresolved` | 15 | 保存済みの別根拠と予測不能 | train/val の12件中11件は同一 `ball_event_id` に系列側の番号または候補がある。例は `serve_attempts/23/serve_number` と `match_sequence_options/5/evidence/serves/1/attempt/serve_number`。残る `clip_039/e001` はクリップ開始フレームがサーブより遅い可能性があり、当該区間の情報で先行の試行回数を識別できない。 |
| `terminal_gt_visual_serve_result_unknown` | 14 | 保存済みの別根拠と新しい推定 | train/val の11件中10件は同一 `ball_event_id` に `serve_attempts.result` または `shot_geometry_features.landing_result` / `quality_json.line_call_nominal` がある。例は `serve_attempts/22/result`、`shot_geometry_features/111/quality_json/line_call_nominal`。残る1件は新しい着弾かネット接触の判定が必要。 |
| `serve_result_unobserved` | 7 | 新しい推定 | 既存のサーブ試行は `result=unknown`。サーブ後の着弾候補、ネット接触、相手の返球を照合する。コートの前後関係が取れる場面と最初の着弾が映らない場面で必要な観測が異なる。 |
| `landing_bin_unresolved` | 4 | 新しい推定 | `shot_geometry_features.bins_json` と着弾時の相手側に必要な観測が足りない。打者側の解決から着弾座標を打者座標系へ移す必要がある。 |
| `point_truncated` | 4 | 現在の観測範囲では原理的に予測不能 | `shot_geometry_features.landing_missing_reason`。クリップ外にある未観測の着弾を確かめるには元動画の後続区間または追加入力が要る。 |
| `service_box_side_unknown` | 4 | 保存済みの別根拠 | 同じサーブの `match_sequence_points.attempts.*` と選択遷移の `facts.service_court` にコート側があるなら、`shot_geometry_features` の着弾座標を該当サービスボックスと照合できる。系列の側が複数残る場合は新しい推定が要る。 |
| `contact_coordinates_missing` | 3 | 新しい推定 | `shot_geometry_features` の打点座標なし。打点付近のボール3Dを再推定するか、追加観測を要する。 |
| `human_review_conflict` | 1 | 現在の確定資料では原理的に予測不能 | `point_outcome_gt_labels.evidence_json.human_review_conflict`。train の `clip_006` の勝者と終了原因は、人間の確認が確定するまで照合を保留する。 |
| `contact_probable` | 0 | 保存済みの予測あり | 接触種と細分類の46記録すべてが `ball_events.kind` / `subtype` を候補として持つ。V4 同一出典のため独立な正解率は求められない。 |

`gt_serve_number_unresolved` と `terminal_gt_visual_serve_result_unknown` の件数は、採点対象 split の GT 保留を非GTの同種事実に `ball_event_id` で結び、確定値または台帳の予測の有無で確認した。表で「あるなら」とした経路は候補の組み立て方を示す。個々の値の正しさは監査の独立参照で確かめる必要がある。
