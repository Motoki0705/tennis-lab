## 親からの追加の文脈（Issue にないもの）

- #4779（PR #4794）と #4780（PR #4787）はマージ済み。新しい規則名は、それぞれの PR と analytics の README の最善推定・位置の節にある。
- 検証用の DB は自分で作る: `match-build start-database --container tl4781-<名前> --volume tl4781-<名前> --owner tl4781-<名前>` で作り、返る port と instance を `TENNIS_WEB_DB_*` に入れて `build-match.sh data/tennis_multiview/matches/match_001 --prepare` を実行し、`metrics generate --mode reviewed_sequence` を strict と `--best-estimate` で作る（メイン checkout の `.worktree-outputs/p4504-deploy/4504-deploy/reviewed-r2.sh` が手順の例。`--terminal-gt-sources human_reviewed,human_corrected --terminal-gt-min-confidence high`）。終わったら自分の DB だけを消す。`tennis-web-production-*` と `tl4504-*` には接続しない。
- browser-auth の試験は `src/tennis_web/frontend` で `TENNIS_WEB_BROWSER_DATABASE_URL=<自分の DB の builder の URL> TENNIS_WEB_BROWSER_MATCH_ID=1 npx playwright test --config=playwright.auth.config.ts` で動く。試験の前に Web 用スキーマ（`admin db upgrade`、`init-auth.sql`）と `publish-match-list` が要る。frontend の `node_modules` はシンボリックリンクだと Turbopack が解決できないので、自分の worktree で `npm ci` する。
- 変更前（e79380cce）の browser-auth の結果: reviewed の DB で 14 件中、最善推定の表示より前に書かれた 2 件が落ちる（real-match.spec.ts の「得点したポイントは対象外」、shot-screens.spec.ts のエリアの率の文字一致）。画面の値自体は正しい。
- 共有の `.venv` に alembic がなければ、ストレージ層の README の手順で自分の worktree の環境を用意する。メインの `.venv` に `uv sync` しない。
- 本番（tennis-lab.net）には触れない。PR は用意して ready にするが、マージは親が本番の切り替えに合わせて決める（画面の変更を main に入れると Vercel が本番へ自動デプロイし、本番の API は 12/6 版のため試合詳細が壊れる）。
- PR 本文は日本語。画面の確認は、実在の人が写らない形（文字・表の抜き出し）で示す。選手の表示名は書かない。
