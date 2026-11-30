`main` 向けに ready PR を2本作成しました。

- 実装 `codex/parent-2748-issue-2935-primary` · HEAD `5d93c2d8c177714ed8ff47c7123315cbc29c5b8d` · [PR #2955](https://github.com/Motoki0705/tennis-lab/pull/2955)
- 実測記録 `codex/parent-2748-issue-2935-record` · HEAD `8a2159a840f1192f23ac3582471a2c6afb717982` · [PR #2956](https://github.com/Motoki0705/tennis-lab/pull/2956)

初期 A 側を +Y に訂正し、固定69クリップを再実行しました。両モードで判定できた同一フレーム・同一コート側の A/B は **84,680件すべて一致**しました。打球帰属は GT が A 141件・B 161件、Auto が A 157件・B 181件です。GT は確定値356・上下限454セル、Auto は参考推定8セルを出しました。

最終実装 HEAD で単体271件、PostgreSQL結合32件、境界検査48件が通過しました。Ruff・mypy・`db check` も通過し、Alembic head は `0004` の1本です。記録ノード121は再現出力と一致し、知識グラフと再現パスの検査を通過しました。

終了原因 GT の接続は C1、Auto のポイント・サーブ試行の接続は C3 の担当です。両 PR の CI が起動したことを確認しました。 [実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46331234578) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46331296393)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}