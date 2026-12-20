## 親からの追加の文脈（Issue にないもの）

- 検証用の DB は自分で作る: `match-build start-database --container tl4816-<名前> --volume tl4816-<名前> --owner tl4816-<名前>` で作り、返る port と instance を `TENNIS_WEB_DB_*` に入れて `build-match.sh data/tennis_multiview/matches/match_001 --prepare` を実行し、`metrics generate --mode reviewed_sequence` を strict と `--best-estimate` で作る（メイン checkout の `.worktree-outputs/p4504-deploy/4504-deploy/reviewed-r2.sh` が手順の例。`--terminal-gt-sources human_reviewed,human_corrected --terminal-gt-min-confidence high`）。終わったら自分の DB だけを消す。`tennis-web-production-*` と `tl4504-*` には接続しない。
- 共有の `.venv` に alembic がなければ、ストレージ層の README の手順で自分の worktree の環境を用意する。メインの `.venv` に `uv sync` しない。
- 本番（tennis-lab.net）には触れない。画面のコードは変えない。
- PR 本文は日本語。画面の確認は、実在の人が写らない形（文字・表の抜き出し）で示す。選手の表示名は書かない。
- `verify_match` は API を TestClient で動かす。検証用アカウントは自分の DB にだけ作り、`admin approve`・`grant-match`・`media-consent ... grant` を付けてから、`src.tennis_web.backend.tokens.sign_token` で作ったトークンを `TENNIS_WEB_VERIFY_TOKEN` に入れる（映像の同意がないと、点の `media.clipId` が null になり照合が別の箇所で止まる）。
- 親の確認で使った出力（main a6dd680f9）: メイン checkout の `.worktree-outputs/p4504-deploy/4504-deploy/main-a6dd680f9/{strict,best}[local path]`。
