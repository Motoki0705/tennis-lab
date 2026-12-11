`--batch` を追加し、同じ依頼の登録操作を順に実行して1本のPRにまとめられるようにしました。後続の操作は先に生成した論文・メモのIDを参照できます。変更は読書ライブラリのMarkdown最大20ファイルに限定し、途中で失敗した場合は作業をローカルに残して停止します。

一時リポジトリで、論文カード・読書記録・メモ・関係2件を1本のPRでマージできることを確認しました。関連80件、追加したバッチ検証5件、pre-commitに合格しました。

追加コミットのpush前規約テストを独立jobで実行中です。合格後に同じブランチをpushし、[PR #4398](https://github.com/Motoki0705/tennis-lab/pull/4398) の検証記録を更新します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T172029Z_0585f2f34f8b_reading-batch-prepush"]},"pr":4398,"head":"704c9864337e1f5023fd1a3fcc93aca446e14f97","verification":[{"status":"passed","summary":"追加e2e 5件を含む関連80件とpre-commitに合格。5操作の1PR反映、途中失敗、後続ファイルの公開検査、20ファイル上限、再送を確認"},{"status":"not_run","summary":"追加コミットのpush前規約テストを独立jobで実行中。PRのリモートHEADは更新前"}]}