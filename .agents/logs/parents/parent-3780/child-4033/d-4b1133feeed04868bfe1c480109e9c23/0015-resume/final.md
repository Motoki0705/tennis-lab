実データ3クリップの通し実行は、終了値3で人の終了原因レビュー待ちに到達しました。[PR #4126](https://github.com/Motoki0705/tennis-lab/pull/4126) の `21e2b5a8b601af27a146942a4248ad8b45ab8dbd` で、公開目録を生成し、取り込み・打者・幾何・選手IDと終了原因3件の保存まで完了しました。実行結果には、レビューを保存して同じコマンドを再実行する案内があり、専用DBの片付けも受領記録で確認しました。

Codexは3クリップとも初回で完了しました。実行ログの366コマンドに既存注釈への参照はありませんでした。

全チェックサムの照合、既存注釈との比較、明示的なAIモードの集計、レビュー画面の準備を独立ジョブに登録しました。結果を受け取り次第、[記録PR #4127](https://github.com/Motoki0705/tennis-lab/pull/4127) に追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T233011Z_268c049e7e32_issue-4033-direct-match-evidence"]},"pr":4126,"head":"21e2b5a8b601af27a146942a4248ad8b45ab8dbd","verification":[{"status":"passed","summary":"実データ3クリップを1回の起動で公開し、終了原因3件を保存して人のレビュー待ちを案内し、予定した終了値3で停止"},{"status":"passed","summary":"Codexは3クリップとも1試行で完了し、ログに既存注釈への参照なし。専用DBの片付けは受領記録で確認"},{"status":"not_run","summary":"全チェックサムの照合、注釈比較、AIモード集計、レビュー画面の準備を独立ジョブに登録し、結果待ち"}]}