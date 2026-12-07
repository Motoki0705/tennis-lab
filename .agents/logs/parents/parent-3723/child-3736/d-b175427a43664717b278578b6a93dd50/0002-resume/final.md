#3736 を実装し、[PR #3756](https://github.com/Motoki0705/tennis-lab/pull/3756) をレビュー可能な状態で作成しました。ブランチは `codex/parent-3723-issue-3736-primary`、HEADは `beabdac3f4a767be1394fda8d1a1058aaca92388` です。

実行状況を開くと、稼働中の親の最新の行動と、実行中・対応が要る子が読めます。他の子は状態別の件数から開けます。詳細には既存の公開要約を表示し、10秒更新後も選択・開閉・スクロール位置を保持します。未登録セッションは、前景の作業ディレクトリを優先してtennis-lab配下と確認できた会話に絞っています。

Chromiumを含む掲示板関連753件、push前の規約テスト194件、pre-commitが通りました。実データでは初回取得が1.732秒と2.044秒、次回更新はHTTP 200、旧APIはHTTP 404でした。ポート8790の掲示板は稼働を継続しています。

実データの画像は[ローカル保存先]([local path])にあります。

- 変更前 `3736-before-desktop.png`、`3736-before-mobile.png`
- 変更後 `3736-after-desktop.png`、`3736-after-mobile.png`、`3736-after-desktop-groups.png`、`3736-after-mobile-detail.png`

正式レビューとマージ後確認が残っています。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3756,"head":"beabdac3f4a767be1394fda8d1a1058aaca92388","verification":[{"status":"passed","summary":"掲示板関連753件。掲示板Web147件はPlaywright Chromiumでの幅1440px・1150px・390px、キーボード操作と10秒更新を含む"},{"status":"passed","summary":"同一HEADのpush前規約テスト194件が79.75秒で終了値0。pre-commitのRuffとmypyも合格"},{"status":"passed","summary":"実データの前後6画面をローカル保存。変更後の初回取得1.732秒・2.044秒、次回更新HTTP 200、旧API HTTP 404を確認"}]}