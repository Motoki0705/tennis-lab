#3048 を実装し、[ready PR #3067](https://github.com/Motoki0705/tennis-lab/pull/3067) を作成しました。

- Branch `codex/parent-2891-issue-3048-primary`
- HEAD `f1b0f28351d14cafee2df66c6c2bd855f2234143`

`merge-rebind` で実行根拠・HEAD・base・閉鎖対象を照合し、`merge-continue` で同じ run を再開できます。再合意後に新しい正式レビューを経て Issue が閉じることと、base 付替え後に作成 worker とレビュー済み差分を照合して完了できることを E2E で確認しました。未登録の手動 worker は、元の終了済み runner 記録と現 HEAD を照合できる場合に登録できます。

`review-preflight` の一括診断と `merge-parked` の読み取りも検証しました。実ホストでは親待ち 23 run、読取エラー 0 件でした。ローカルは新規 E2E 5件、既存回帰 229件、開発規約 36件と pre-commit が通過しました。

PR のチェックは起動済みです。CI の結果と、本番での結び直し・merge は未確認です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}