親からの補足（Issue にない事情）:

- 基準の数値（3,304 セル、保留理由を持つセル 2,777）は、次のコマンドで作った結果から数えた。main の repo root から、cpu 依存を入れた venv で実行し、22 分で終わった。
  `python -m src.tennis_scene.analytics match-build run data/tennis_multiview/matches/match_001 --output <出力先> --mode annotated_sequence --database keep --strict`
  reviewed_sequence モードは 32 クリップに人の確認がなく、入力待ちで止まるので使わない。
- 親はセルを次の経路で数えた。統計の DB から `read_statistics_tables(conn, match_context, owner, mode, None, None, manifest)` を読み、`statistics_ledger` → `practical_input` → `aggregate_statistics` を通す。そのとき作られる各セル（`statistics._cell`）の `status` と `unknown_by_reason` を集めた。「保留理由を持つセル」は `unknown_by_reason` が空でないセル。母集団が空の unavailable は保留に数えない。集計手段を作るときの照合に使える。
- 本番の Web DB には触れない。`--database keep` の一時コンテナを使い、終わったら自分で消す。
- 公開 repo なので、選手名（match.json の sides の値など）を Issue・PR・コメントに書かない。
