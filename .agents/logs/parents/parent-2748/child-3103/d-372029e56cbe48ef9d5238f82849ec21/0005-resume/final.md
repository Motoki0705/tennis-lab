`main` 向けの ready PR を作成しました。本文に `Closes #3103`、変更前の監査表、規則の出典、検証結果を記載しました。 [PR #3123](https://github.com/Motoki0705/tennis-lab/pull/3123)

- ブランチは `codex/parent-2748-issue-3103-primary`、HEAD は `a7f18268664485cef2111e4133b91844b9490a2d` です。
- `CourtSide` の再エクスポートを削除しました。修正後の関連テスト187件、Ruff・mypy、規約テスト277件が通過しました。規約テストの実測は223.67秒です。
- 明治4cam の69点で、Clip Studio 表示、C4 候補レコード、統計の得点機会が変更前とバイト単位で一致しました。

ソフトテニスのロングマッチでは、次セットのサービス権とコートの側を公式資料で確定できなかったため、該当する遷移を `UnverifiedRule` で明示的に保留します。明治4cam は9ゲームマッチです。PR の CI はキュー投入を確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}