#3734の実装を `f402e144edb980e9ccfcbf41d1c9a106984f4ff3` にコミットしました。実行状況は毎回Herdrを読み、担当世代まで一致した親だけを収集します。ローカル収集中の重複要求にはHTTP 202を返し、画面は直前の表示を保持します。

実データの予備計測は初回2.19秒、続く取得2.21秒でした。対象テスト、pre-commit、push前の規約テスト194件が通りました。

関連回帰テスト、変更前後の各5回計測、Playwrightでの30秒・60秒確認を独立ジョブに投入しました。比較用の開発サーバーには専用の起動ロックと空きポートを使います。ジョブの結果を受けて受入条件を照合し、pushとPR作成に進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T105935Z_3bba9f79b403_board-3734-verify"]},"pr":null,"head":"f402e144edb980e9ccfcbf41d1c9a106984f4ff3","verification":[{"status":"passed","summary":"取得の重複防止、Herdr障害、担当の復帰、秘匿判定の一致を対象テストで確認"},{"status":"passed","summary":"pre-commitとpush前の規約テスト194件に合格。規約テスト所要68.06秒"},{"status":"passed","summary":"実データの予備計測で初回2.19秒、続く取得2.21秒。両方ともHTTP 200"},{"status":"not_run","summary":"関連回帰テスト、変更前後の正式計測、Playwrightの結果は独立ジョブから受領待ち"}]}