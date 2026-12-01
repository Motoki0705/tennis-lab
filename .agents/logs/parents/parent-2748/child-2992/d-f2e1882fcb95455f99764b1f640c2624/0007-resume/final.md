#2992 の実装を `main` 向けの ready PR として作成しました。 [PR #3023](https://github.com/Motoki0705/tennis-lab/pull/3023)

- PR HEAD は `2f94f1d9d9f5dde2fc5ffe8db85aafe84ebf6633` です。
- `origin/main` の `624d85b0b0fa89c2e27dd99aa80b9f2dee5b7f7d` を競合なくマージしました。
- 単体テスト202件（追加4件）、PostgreSQL 17 結合テスト2件、境界検査48件が成功しました。変更した Python 2ファイルの Ruff・mypy も通過しました。

train/val の全候補で終了原因・得点チームの判定は0件でした。採用見送りの根拠と停止条件をPR本文に記載しました。記録PRは実装のマージ後に提出する予定です。PR CI は起動済みで、結果確認は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}