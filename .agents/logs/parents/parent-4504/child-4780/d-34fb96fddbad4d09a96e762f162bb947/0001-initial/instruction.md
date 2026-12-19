## 親からの追加の文脈（Issue にないもの）

- 調査の結果（読み取りだけで作った。規則ごとの対象の ID・例・シミュレーションの数）: メイン checkout の `.worktree-outputs/p4504-deploy/4504-deploy/classify/` にある `sequence-shot-serve.{json,md}` と `gt-loss-position.{json,md}`。設計の入力として読む。見込みの数はメモリ上のシミュレーションで、実装後に測り直す。
- 変更前の集計（e79380cce、main と同じ `src`）: 同じ場所の `4504-deploy/reviewed-r2/{strict,best}[local path]`（reviewed_sequence）と `4504-deploy/{strict,best}[local path]`（annotated_sequence）。生成の手順は `4504-deploy/reviewed-r2.sh` と `4504-deploy/generate.sh`。
- 自分の検証用 DB は `match-build start-database --container <名前> --volume <名前> --owner <名前>` で作り、返る port と instance を `TENNIS_WEB_DB_*` に入れて `build-match.sh data/tennis_multiview/matches/match_001 --prepare` を実行する（README の手順）。名前は `tl<子の番号>-` で始める。終わったら自分の DB だけを消す。他の DB（`tennis-web-production-*`、`tl4504-*`）には接続しない。
- 共有の `.venv` に alembic がなければ、ストレージ層の README の手順で自分の worktree の環境を用意する。メインの `.venv` に `uv sync` しない。
- 本番（tennis-lab.net、`tennis-web-production-*`）には触れない。画面のコード（`src/tennis_web/frontend`）は変えない。
- PR 本文は日本語。前後の数は表にし、変わったセルの説明を付ける。選手の表示名は書かない（player_01 などの ID だけ）。
- #4779 が並行して `statistics.py` などを変える。位置の部分（`_position_samples`・`_position_cells`・`positioning.py`）にとどめ、衝突したら main に合わせて直す。
