親からの補足（Issue にない事情）:

- 土台は #4506（PR #4533）。最善推定は `match-build run ... --best-estimate` で作り、出力は `<出力先>[local path]` に分かれる。両モードの保留は `python -m src.tennis_scene.analytics metrics compare-holds <strict の statistics.json> <最善推定の statistics.json>` で並べて数えられる。推定の記録は `EstimatedInput` を `Sample.with_estimates` で渡す。使い方は analytics README の「Best estimates and hold counts」にある。
- PR #4533 時点の match_001 69 クリップ・annotated_sequence の数え方: 全 3,304 セルのうち、保留理由を持つセルは strict で 2,777、最善推定で 2,722。理由ごとのセル数は PR #4533 本文の表にある。1 つのセルに複数の理由が付くことが多いので、理由を 1 つ消してもセルの保留はすぐには減らない。目標は親全体で 165 セル未満（5% 未満）。
- アクティブでないボールの区間（全カメラが `no_active_ball`）の扱いは #4506 で入った。ただし、match_001 の AI ボール注釈には `no_active_ball` の状態が 1 件もない。そのため、この試合の保留を減らす規則として当てにしない。
- #4508（幾何・当てはめ）、#4510（打者・選手・チーム）、#4511（得点・系列・統計）は並行して進み、同じファイル（`statistics.py`、`serve_analysis.py` など）に触れる。先にマージされたものがあれば main に追従し、strict の比較元もその時点の main にする。
- 実行環境: main の repo root で cpu 依存を入れた venv を使うと、1 回のビルドが約 20 分かかった。reviewed_sequence モードは 32 クリップに人の確認がなく入力待ちで止まるので使わない。`--database keep` の一時コンテナは、終わったら自分で消す。本番の Web DB には触れない。
- 公開 repo なので、選手名（match.json の sides の値など）を Issue・PR・コメントに書かない。AI 注釈の evidence の文（服装や外見の記述を含む）も PR に貼らない。

- #4533 の出力の形: レポートの `estimation_mode`、DB の `metric_snapshots` の `filters.estimation_mode`（`snapshot_policy`）でモードを判別できる。推定入力の数は、セルの `filters.confirmation_evidence.estimated_input_count` と `estimated_inputs` にある。統計の版は `analytics_statistics.v20` に上がった（v19 は過去の版として読める）。
- 本番の Web への反映はこの子の範囲外。画面の確認にスクリーンショットを使うときは、デモデータか、選手名を伏せた表示にする。実在の選手が映る動画・静止画は PR に添付しない。
- #4506 の修正ワーカーの報告では、main（ea640efb7）でも Web の日本語表示テスト `src/tennis_web/tests/test_statistics_copy.py::test_every_known_statistics_reason_has_japanese_copy` が落ちる。訳が足りないのは `trajectory_coverage_gap`、`trajectory_flights_disagree`、`trajectory_missing_3d`、`trajectory_residual_too_large`、`outcome_gt_winner_end_unavailable` の 5 つ。最善推定で残る理由も画面に出るので、この子で訳を足す。着手時の main でまだ落ちるかを先に確かめる。
