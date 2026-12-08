#3736 の実行状況タブを「いま」の一覧に置き換えました。親の最新の行動と、実行中・対応が要る子を一覧に出し、その他の子は状態別の件数から開けます。未登録セッションは、Herdrの作業ディレクトリでtennis-lab配下と確認できた会話に絞りました。

`codex/parent-3723-issue-3736-primary` のコミットは `beabdac3f4a767be1394fda8d1a1058aaca92388` です。Chromiumを含む掲示板Web 147件、関連テスト307件、pre-commitが通りました。実データでは初回取得が1.7〜2.0秒で、次回更新はHTTP 200、旧APIは404でした。

比較画像は指定のローカルディレクトリに保存しました。

- 変更前 `3736-before-desktop.png`、`3736-before-mobile.png`
- 変更後 `3736-after-desktop.png`、`3736-after-mobile.png`、`3736-after-desktop-groups.png`、`3736-after-mobile-detail.png`

push前の規約テストと投稿・呼び鈴の回帰テストをローカルジョブに投入しました。成功を確認してから、同じHEADをpushしてready PRを作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T122816Z_454bb835a03f_board-message-regression","20261207T122820Z_7920dd8cceba_prepush"]},"pr":null,"head":"beabdac3f4a767be1394fda8d1a1058aaca92388","verification":[{"status":"passed","summary":"掲示板Web 147件。Playwright Chromiumの1440px・1150px・390px、操作と10秒更新を含む"},{"status":"passed","summary":"掲示板コア・名簿・I/O・fence・単体テスト307件と、pre-commitのRuff・mypyが合格"},{"status":"passed","summary":"独立した開発起動で実データの前後画像を保存。変更後の通常取得1.732秒・2.044秒、次回更新HTTP 200、旧API HTTP 404を確認"}]}