事実台帳と `facts export` CLI を実装し、[PR #3719](https://github.com/Motoki0705/tennis-lab/pull/3719) を ready で作成しました。

- ブランチ `codex/parent-3714-issue-3716-primary`
- HEAD `a157dc981aa8e88fac8d1282774fdbd4c8f48e89`

明治 V6 の69クリップから6,266記録を出力しました。確定は4,136件、保留は1,172件（根963件・継承209件）、対象外は958件です。全記録が契約検査を通過し、同じスコープからの2回の出力はバイト単位で一致しました。

レビュー済み `practical.v1` が採用した名目ライン判定1,452件と最近傍区分4,037件は全件一致しました。統計実行時の経路選択が必要な99記録には `prediction_requires_statistics_runtime` を付け、予測欄を空にしました。V6 での推定着地の採用は0件で、その投影は単体テストで確認しました。内訳と照合結果は PR 本文に記載しています。

Analytics・db_qa の809件、Web の128件、最終 HEAD の対象16件、push 前の規約検査289件が通過しました。pre-commit の Ruff と mypy も通過しています。

- 専用 DB `tennis-lab-3714-v6` は `127.0.0.1:55616` で稼働中。所有者ラベル `parent-3714`、ボリューム `tennis-lab-3714-v6-pgdata`
- `owner_team_id=1`、`ingest_run_id=1`、`match_context_id=1`
- OUT [outputs/issue-3716/v6](https://github.com/Motoki0705/tennis-lab/blob/a157dc981aa8e88fac8d1282774fdbd4c8f48e89/outputs/issue-3716/v6)
- 台帳 SHA-256 `648b543bac170f94f18b197a756e9dd6e0267a3fd5bf1d0f316816d70dfa8484`

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}